from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from phishme import __main__
from phishme.rag import EvidenceStore, HashingEmbedder
from phishme.slm import SlmGeneration
from phishme.v4_eval import (
    COMPARISON_LADDER_RUNGS,
    V4_COMPARISON_SCHEMA,
    default_prompt_injection_suite,
    load_phishpedia_v4_rows,
    prepare_v4_splits,
    run_comparison_ladder,
)

pytest.importorskip("faiss")


def _synthetic_v4_raw_records(n_train: int = 36, n_test: int = 24) -> list[dict]:
    rows = []
    for idx in range(n_train):
        phish = idx % 2 == 1
        if phish:
            url = f"https://paypa1-secure-{idx}.com/verify"
            html = (
                f"<html><head><title>PayPal Verify {idx}</title></head>"
                f"<body><h1>Confirm PayPal Account</h1>"
                f"<form action='https://harvest{idx}.net/p'><input type='password'></form></body></html>"
            )
        else:
            url = f"https://www.paypal.com/help/article-{idx}" if idx % 4 == 0 else f"https://docs-site-{idx}.org/guide"
            html = (
                f"<html><head><title>PayPal Help Center {idx}</title></head>"
                f"<body><h1>Help Center</h1><p>Official PayPal documentation.</p></body></html>"
                if idx % 4 == 0
                else f"<html><head><title>Open Source Docs {idx}</title></head>"
                f"<body><h1>Reference</h1><p>Library guide {idx}.</p></body></html>"
            )
        rows.append(
            {
                "url": url,
                "html": html,
                "label": 1 if phish else 0,
                "split": "train",
                "date": f"2023-01-{(idx % 28) + 1:02d}T12:00:00Z",
            }
        )

    for idx in range(n_test):
        phish = idx % 2 == 1
        if phish:
            url = f"https://microsoft-alert-test-{idx}.net/signin"
            html = (
                f"<html><head><title>Microsoft 365 Security {idx}</title></head>"
                f"<body><h1>Verify Microsoft Password</h1>"
                f"<form action='https://steal{idx}.net/collect'><input type='password'></form></body></html>"
            )
        else:
            url = f"https://benign-test-{idx}.org/docs"
            html = (
                f"<html><head><title>Benign Guide {idx}</title></head>"
                f"<body><h1>Documentation</h1><p>Normal public reference page {idx}.</p></body></html>"
            )
        rows.append(
            {
                "url": url,
                "html": html,
                "label": 1 if phish else 0,
                "split": "test",
                "date": f"2023-03-{(idx % 28) + 1:02d}T12:00:00Z",
            }
        )
    return rows


class _HeuristicFakeBackend:
    """Deterministic fake SLM backend simulating progressive gains across the Comparison Ladder."""

    model_id = "fake-qwen2.5-3b-eval"

    def __init__(self) -> None:
        self.active_adapter = "base"

    def set_adapter(self, adapter_name: str) -> None:
        self.active_adapter = adapter_name

    def generate_verdict(
        self,
        messages: tuple[dict[str, str], dict[str, str]],
        *,
        adapter_name: str,
        max_new_tokens: int = 192,
    ) -> SlmGeneration:
        self.set_adapter(adapter_name)
        user = messages[1]["content"]
        has_pw = "has_password_field=1" in user
        has_ext_form = "external_form_submit=1" in user
        has_impersonation = "relation=impersonation_candidate" in user
        has_owner = "relation=official_owner" in user

        # Extract valid brand/precedent IDs from the prompt so citations stay grounded
        citations: list[str] = []
        for token in user.split():
            if token.startswith(("[brand:", "[prec:")):
                cid = token.strip("[]")
                if cid not in citations and len(citations) < 2:
                    citations.append(cid)

        if adapter_name == "rag":
            logit = 3.2 if (has_impersonation or (has_pw and has_ext_form)) else (-3.0 if has_owner else -2.2)
            latency = 420.0
        elif adapter_name == "base":
            logit = 2.0 if (has_impersonation or has_pw) else -1.5
            latency = 380.0
        else:
            logit = 2.4 if (has_pw and has_ext_form) else -2.0
            latency = 310.0

        verdict_str = "phishing" if logit > 0 else "benign"
        payload = {
            "verdict": verdict_str,
            "rationale": f"Evaluated with {adapter_name} adapter based on observed signals.",
            "evidence_citations": citations if "RETRIEVED EVIDENCE STORE" in user else [],
            "dom_signals": ["has_password_field"] if has_pw else [],
        }
        return SlmGeneration(
            phishing_logit=logit,
            benign_logit=0.0,
            raw_json_text=json.dumps(payload),
            adapter_name=adapter_name,
            latency_ms=latency,
        )


def test_prepare_v4_splits_enforces_zero_leakage_group_overlap_and_frozen_test():
    raw = _synthetic_v4_raw_records(n_train=36, n_test=24)
    # Inject a deliberate domain overlap between a train record and test record; test must stay untouched
    # while overlapping leakage group is excluded from train/val!
    raw.append(
        {
            "url": "https://benign-test-0.org/extra-page",
            "html": "<html><head><title>Overlap</title></head><body><p>Overlap</p></body></html>",
            "label": 0,
            "split": "train",
            "date": "2023-01-05T00:00:00Z",
        }
    )

    splits = prepare_v4_splits(raw, seed=42)
    assert set(splits) == {"train", "validation", "test"}
    assert len(splits["train"]) > 0
    assert len(splits["validation"]) > 0
    assert len(splits["test"]) == 24

    for left_name in ("train", "validation", "test"):
        for right_name in ("train", "validation", "test"):
            if left_name >= right_name:
                continue
            left_groups = {r["leakage_group"] for r in splits[left_name]}
            right_groups = {r["leakage_group"] for r in splits[right_name]}
            assert not (left_groups & right_groups), f"group overlap {left_name}/{right_name}"


def test_run_comparison_ladder_produces_four_pillar_report_and_passes_gates(tmp_path: Path):
    splits = prepare_v4_splits(_synthetic_v4_raw_records(n_train=36, n_test=24), seed=42)
    embedder = HashingEmbedder(dimension=64)
    store_dir = tmp_path / "store"
    with EvidenceStore.build(splits["train"], embedder=embedder, output_dir=store_dir) as store:
        # Deliberately give Linear Baseline noisy scores so RAG-FT beats it via paired bootstrap
        rng = np.random.default_rng(7)
        val_lin = rng.uniform(0.2, 0.8, size=len(splits["validation"]))
        test_lin = rng.uniform(0.2, 0.8, size=len(splits["test"]))

        report = run_comparison_ladder(
            splits,
            linear_scores_val=val_lin,
            linear_scores_test=test_lin,
            slm_backend=_HeuristicFakeBackend(),
            store=store,
            output_dir=tmp_path / "eval_out",
            seed=42,
            resamples=500,
            peak_vram_gb=4.2,
        )

    assert report["schema"] == V4_COMPARISON_SCHEMA
    assert report["model_id"] == "fake-qwen2.5-3b-eval"
    assert report["is_mock_backend"] is False
    assert tuple(report["rungs"].keys()) == COMPARISON_LADDER_RUNGS
    assert report["pillars"]["rag_retrieval"]["zero_leakage_audit"]["passed"] is True
    assert report["pillars"]["groundedness_and_security"]["valid_json_rate"]["rag_ft"] == 1.0
    assert report["pillars"]["groundedness_and_security"]["citation_faithfulness_rate"]["rag_ft"] == 1.0
    assert report["pillars"]["groundedness_and_security"]["prompt_injection"]["total_cases"] == len(
        default_prompt_injection_suite()
    )
    assert report["pillars"]["local_resources"]["vram_measured"] is True
    assert report["pillars"]["local_resources"]["vram_gate_pass"] is True
    assert report["pillars"]["local_resources"]["latency_gate_pass"] is True
    assert "rag_ft_vs_linear_baseline" in report["pillars"]["detection"]["paired_bootstrap_vs_linear"]
    assert (tmp_path / "eval_out" / "v4-comparison-report.json").exists()
    assert (tmp_path / "eval_out" / "v4-calibration.json").exists()


def test_load_phishpedia_v4_rows_preserves_html_and_family_id(tmp_path: Path):
    phish_zip = tmp_path / "phish.zip"
    benign_zip = tmp_path / "benign.zip"
    with zipfile.ZipFile(phish_zip, "w") as zf:
        zf.writestr(
            "site1/info.txt",
            "{'url': 'https://paypa1-kit.com/login', 'family_id': 'kit42', 'isotime': '2023-02-01T00:00:00Z'}",
        )
        zf.writestr("site1/html.txt", "<html><head><title>PayPal</title></head><body><h1>Confirm</h1></body></html>")
    with zipfile.ZipFile(benign_zip, "w") as zf:
        zf.writestr("good1/info.txt", "https://example.org/docs")
        zf.writestr("good1/html.txt", "<html><head><title>Docs</title></head><body><p>Hello</p></body></html>")

    rows = load_phishpedia_v4_rows(phish_zip, benign_zip)
    assert len(rows) == 2
    assert rows[0]["family_id"] == "kit42"
    assert "<h1>Confirm</h1>" in rows[0]["html"]
    assert rows[1]["label"] == 0


def test_v4_cli_end_to_end_smoke_brand_prepare_index_train_dry_run_and_eval(tmp_path: Path):
    raw_jsonl = tmp_path / "raw.jsonl"
    raw_rows = _synthetic_v4_raw_records(n_train=36, n_test=20)
    raw_jsonl.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    assert __main__.main(["v4-brand-validate"]) == 0

    splits_dir = tmp_path / "splits"
    assert (
        __main__.main(
            ["v4-prepare", "--records", str(raw_jsonl), "--output", str(splits_dir), "--seed", "42"]
        )
        == 0
    )
    assert (splits_dir / "splits-manifest.json").exists()

    store_dir = tmp_path / "store"
    assert (
        __main__.main(
            [
                "v4-index",
                "--splits-dir",
                str(splits_dir),
                "--output",
                str(store_dir),
                "--embedder",
                "hashing",
            ]
        )
        == 0
    )
    assert (store_dir / "manifest.json").exists()

    artifacts_dir = tmp_path / "artifacts"
    assert (
        __main__.main(
            [
                "v4-train",
                "--splits-dir",
                str(splits_dir),
                "--store-dir",
                str(store_dir),
                "--output",
                str(artifacts_dir),
                "--embedder",
                "hashing",
                "--dry-run",
            ]
        )
        == 0
    )
    assert (artifacts_dir / "model-linear.json").exists()
    assert (artifacts_dir / "adapter-closed-book" / "train-plan.json").exists()
    assert (artifacts_dir / "adapter-rag" / "train-plan.json").exists()

    eval_dir = tmp_path / "eval"
    assert (
        __main__.main(
            [
                "v4-eval",
                "--splits-dir",
                str(splits_dir),
                "--store-dir",
                str(store_dir),
                "--artifacts-dir",
                str(artifacts_dir),
                "--output",
                str(eval_dir),
                "--embedder",
                "hashing",
                "--resamples",
                "200",
                "--mock-backend",
            ]
        )
        == 0
    )
    assert (eval_dir / "v4-comparison-report.json").exists()


def test_load_v4_splits_backfills_page_profile_from_stored_linear_features(tmp_path: Path):
    from phishme.dom_card import extract_dom_card
    from phishme.features import NUMERIC_FEATURES
    from phishme.v4_eval import load_v4_splits

    url = "https://login.example-shop.com/account?x=1&y=2"
    card = extract_dom_card(url, "<html><head><title>Shop</title></head><body>x</body></html>").to_dict()
    del card["page_profile"]  # split files written before Page Profiles existed
    features = {name: 0.0 for name in NUMERIC_FEATURES}
    features.update({"image_count": 7.0, "has_copyright": 1.0})
    row = {
        "sample_id": "s1",
        "url": url,
        "title": "Shop",
        "label": 0,
        "split": "train",
        "date": "",
        "registrable_domain": "example-shop.com",
        "leakage_group": "g1",
        "dom_card": card,
        "dom_features": features,
    }
    for split in ("train", "validation", "test"):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = load_v4_splits(tmp_path)["train"][0]["dom_card"]
    assert loaded.page_profile is not None
    assert loaded.page_profile["image_count"] == 7.0
    assert loaded.page_profile["has_copyright"] == 1.0
    assert loaded.page_profile["equals_count"] == 2.0  # recomputed from the URL, not the zeroed feature
