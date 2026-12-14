from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phishme.dom_card import DistilledDomCard, extract_dom_card
from phishme.rag import EvidenceStore, RetrievalBundle
from phishme.slm.supervision import build_sft_dataset

pytest.importorskip("faiss")


class _TinyEmbedder:
    model_id = "tiny-supervision-embedder"
    dimension = 4

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for idx, text in enumerate(texts):
            low = text.lower()
            out[idx, 0] = float("paypal" in low or "billing" in low)
            out[idx, 1] = float("password" in low or "verify" in low)
            out[idx, 2] = float("python" in low or "docs" in low)
            out[idx, 3] = 0.25
            out[idx] /= float(np.linalg.norm(out[idx]))
        return out


def _build_records():
    rows = []
    for i in range(10):
        phish = i % 2 == 0
        url = (
            f"https://secure-paypa1-check{i}.com/login"
            if phish
            else f"https://docs-site{i}.org/python/guide"
        )
        html = (
            "<html><head><title>PayPal Verify Account</title></head>"
            "<body><h1>Confirm PayPal Password</h1>"
            f"<form action='https://collect{i}.net/post'><input type='password'></form></body></html>"
            if phish
            else "<html><head><title>Python Docs Guide</title></head>"
            "<body><h1>Documentation</h1><p>Open source library reference.</p></body></html>"
        )
        rows.append(
            {
                "sample_id": f"sample_{i:04d}_abcdef",
                "split": "train",
                "leakage_group": f"group-{i}",
                "label": 1 if phish else 0,
                "dom_card": extract_dom_card(url, html),
            }
        )
    return rows


def test_build_sft_dataset_closed_book_and_rag_enforce_logo_dropout_and_valid_citations(tmp_path: Path):
    records = _build_records()
    embedder = _TinyEmbedder()

    closed = build_sft_dataset(records, store=None, mode="closed_book", seed=42)
    assert len(closed) == len(records)
    for ex in closed:
        assert ex.mode == "closed_book"
        assert ex.valid_evidence_ids == ()
        assert "RETRIEVED EVIDENCE STORE" not in ex.messages[1]["content"]
        parsed = json.loads(ex.messages[2]["content"])
        assert parsed["verdict"] == ("phishing" if ex.label == 1 else "benign")
        assert parsed["evidence_citations"] == []
        assert parsed["rationale"]

    with EvidenceStore.build(records, embedder=embedder, output_dir=tmp_path / "store") as store:
        rag_examples = build_sft_dataset(
            records,
            store=store,
            mode="rag",
            retrieval_dropout=0.30,
            seed=42,
        )
    assert len(rag_examples) == len(records)
    dropped_count = sum(1 for ex in rag_examples if ex.retrieval_dropped)
    assert 1 <= dropped_count < len(rag_examples)

    for ex in rag_examples:
        user_msg = ex.messages[1]["content"]
        parsed = json.loads(ex.messages[2]["content"])
        # Self-precedent ID must NEVER appear in user prompt or citations (LOGO)
        self_prec_id = f"prec:{ex.sample_id[:12]}"
        assert self_prec_id not in user_msg
        assert self_prec_id not in parsed["evidence_citations"]
        # Every cited evidence ID must exist in valid_evidence_ids
        assert set(parsed["evidence_citations"]).issubset(set(ex.valid_evidence_ids))
        assert parsed["verdict"] == ("phishing" if ex.label == 1 else "benign")


def test_teacher_rewriter_rejects_flipped_label_or_hallucinated_citations(tmp_path: Path):
    records = _build_records()[:2]
    embedder = _TinyEmbedder()

    class _BadTeacher:
        def rewrite(
            self,
            card: DistilledDomCard,
            evidence: RetrievalBundle | None,
            draft: dict[str, Any],
        ) -> dict[str, Any]:
            if draft["verdict"] == "phishing":
                return {**draft, "verdict": "benign"}  # flipped label -> must be rejected
            return {**draft, "evidence_citations": ["brand:hallucinated"]}  # fake ID -> rejected

    with EvidenceStore.build(records, embedder=embedder, output_dir=tmp_path / "store") as store:
        examples = build_sft_dataset(
            records,
            store=store,
            mode="rag",
            retrieval_dropout=0.0,
            seed=42,
            teacher_rewriter=_BadTeacher(),
        )

    assert len(examples) == 2
    assert json.loads(examples[0].messages[2]["content"])["verdict"] == "phishing"
    assert "brand:hallucinated" not in json.loads(examples[1].messages[2]["content"])["evidence_citations"]

    with pytest.raises(ValueError, match="requires an EvidenceStore"):
        build_sft_dataset(records, store=None, mode="rag")


def _precedent(pid: str, label: int, score: float):
    from phishme.rag.store import PrecedentMatch

    return PrecedentMatch(
        precedent_id=pid,
        sample_id=pid.removeprefix("prec:") + "0000",
        label=label,
        registrable_domain=f"{pid[5:9]}.example",
        title="t",
        split="train",
        leakage_group=pid,
        rrf_score=score,
        dense_score=score,
        bm25_rank=None,
        summary="s",
    )


def test_rationale_names_and_rejects_contradicting_evidence_without_citing_it():
    from phishme.slm.supervision import build_deterministic_rationale

    records = _build_records()
    phish_card, benign_card = records[0]["dom_card"], records[1]["dom_card"]
    mixed = RetrievalBundle(
        brand_matches=(),
        precedent_matches=(_precedent("prec:aaaa11112222", 0, 0.9), _precedent("prec:bbbb33334444", 1, 0.8)),
    )

    phish = build_deterministic_rationale(phish_card, label=1, evidence=mixed)
    assert phish["evidence_citations"] == ["prec:bbbb33334444"]
    assert "Benign precedent prec:aaaa11112222 is outweighed by this page's own signals" in phish["rationale"]

    benign = build_deterministic_rationale(benign_card, label=0, evidence=mixed)
    assert benign["evidence_citations"] == ["prec:aaaa11112222"]
    assert "Phishing precedent prec:bbbb33334444 is not decisive: the page collects no credentials" in benign["rationale"]

    agreeing = RetrievalBundle(brand_matches=(), precedent_matches=(_precedent("prec:cccc55556666", 0, 0.9),))
    plain = build_deterministic_rationale(benign_card, label=0, evidence=agreeing)
    assert "not decisive" not in plain["rationale"] and "outweighed" not in plain["rationale"]


def test_competing_evidence_mode_balances_precedent_labels_and_budget_is_enforced(tmp_path: Path):
    from phishme.slm.prompts import PromptBudget
    from phishme.slm.supervision import _competing_precedents

    pool = (
        _precedent("prec:s1", 1, 0.9),
        _precedent("prec:s2", 1, 0.8),
        _precedent("prec:s3", 1, 0.7),
        _precedent("prec:c1", 0, 0.6),
        _precedent("prec:c2", 0, 0.5),
    )
    chosen = _competing_precedents(pool, label=1, k=4)
    assert chosen is not None
    assert [p.precedent_id for p in chosen] == ["prec:s1", "prec:s2", "prec:c1", "prec:c2"]
    assert _competing_precedents(pool[:3], label=1, k=4) is None

    records = _build_records()
    with EvidenceStore.build(records, embedder=_TinyEmbedder(), output_dir=tmp_path / "store") as store:
        examples = build_sft_dataset(
            records, store=store, mode="rag", retrieval_dropout=0.0, competing_evidence_rate=1.0, seed=7
        )
        assert {ex.evidence_mode for ex in examples} <= {"competing", "natural"}
        competing = [ex for ex in examples if ex.evidence_mode == "competing"]
        assert competing
        for ex in competing:
            user = ex.messages[1]["content"]
            assert "label=phishing" in user and "label=benign" in user
            assert f"prec:{ex.sample_id[:12]}" not in user  # LOGO still holds

        def count(messages: Any) -> int:
            return sum(len(m["content"]) for m in messages) // 4

        budgeted = build_sft_dataset(
            records[:2],
            store=store,
            mode="rag",
            retrieval_dropout=0.0,
            prompt_budget=PromptBudget(max_prompt_tokens=10_000, count_tokens=count),
        )
        assert all(ex.prompt_tokens is not None and ex.prompt_tokens <= 10_000 for ex in budgeted)
        with pytest.raises(ValueError, match="even at the smallest render level"):
            build_sft_dataset(
                records[:1],
                store=store,
                mode="rag",
                retrieval_dropout=0.0,
                prompt_budget=PromptBudget(max_prompt_tokens=10, count_tokens=count),
            )
