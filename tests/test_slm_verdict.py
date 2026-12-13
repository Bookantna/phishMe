from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phishme.dom_card import extract_dom_card
from phishme.rag import BrandMatch, PrecedentMatch, RetrievalBundle
from phishme.slm.runtime import DEFAULT_BASE_MODEL, QloraTrainConfig, train_lora_adapter
from phishme.slm.supervision import build_sft_dataset
from phishme.slm.verdict import (
    BENIGN_DISPLAY_LABEL,
    CalibrationConfig,
    SlmGeneration,
    VerdictThresholds,
    calibrate_temperature,
    score_and_explain,
)


class _FakeSlmBackend:
    model_id = "fake-qwen2.5-3b"

    def __init__(self, responses: dict[str, SlmGeneration]) -> None:
        self.active_adapter = "base"
        self._responses = responses
        self.adapter_history: list[str] = []

    def set_adapter(self, adapter_name: str) -> None:
        self.active_adapter = adapter_name
        self.adapter_history.append(adapter_name)

    def generate_verdict(
        self,
        messages: tuple[dict[str, str], dict[str, str]],
        *,
        adapter_name: str,
        max_new_tokens: int = 192,
    ) -> SlmGeneration:
        self.set_adapter(adapter_name)
        return self._responses[adapter_name]


def _sample_evidence() -> RetrievalBundle:
    return RetrievalBundle(
        brand_matches=(
            BrandMatch(
                brand_id="brand:paypal",
                brand_name="PayPal",
                category="payments",
                relation="impersonation_candidate",
                domain_mismatch=True,
                score=0.92,
                matched_signals=("host_contains_brand:paypa1->paypal",),
                official_domains=("paypal.com",),
            ),
        ),
        precedent_matches=(
            PrecedentMatch(
                precedent_id="prec:abc123def456",
                sample_id="abc123def4567890",
                label=1,
                registrable_domain="evil-kit.net",
                title="PayPal Alert",
                split="train",
                leakage_group="kit-9",
                rrf_score=0.032,
                dense_score=0.88,
                bm25_rank=1,
                summary="title=PayPal Alert; password_form",
            ),
        ),
    )


def test_score_and_explain_uses_calibrated_logits_validates_citations_and_maps_bands():
    card = extract_dom_card(
        "https://secure-paypa1.com/login",
        "<html><head><title>PayPal Login</title></head><body><input type='password'></body></html>",
    )
    evidence = _sample_evidence()

    backend = _FakeSlmBackend(
        {
            "rag": SlmGeneration(
                phishing_logit=3.0,
                benign_logit=0.0,
                raw_json_text=json.dumps(
                    {
                        "verdict": "phishing",
                        "rationale": "Impersonates PayPal on an unofficial domain.",
                        "evidence_citations": ["brand:paypal", "brand:invented_hallucination"],
                        "dom_signals": ["has_password_field"],
                    }
                ),
                adapter_name="rag",
                latency_ms=42.5,
            ),
            "closed_book": SlmGeneration(
                phishing_logit=-0.4,
                benign_logit=0.0,
                raw_json_text=json.dumps(
                    {
                        "verdict": "benign",
                        "rationale": "No strong closed-book signal.",
                        "evidence_citations": [],
                        "dom_signals": ["has_password_field"],
                    }
                ),
                adapter_name="closed_book",
                latency_ms=31.0,
            ),
            "base": SlmGeneration(
                phishing_logit=-3.0,
                benign_logit=0.0,
                raw_json_text="not-valid-json{{{",
                adapter_name="base",
                latency_ms=28.0,
            ),
        }
    )

    thresholds = VerdictThresholds(phishing=0.6, suspicious=0.35)
    rag_verdict = score_and_explain(
        card,
        evidence=evidence,
        backend=backend,
        adapter_name="rag",
        detector_mode="rag_ft",
        calibration=CalibrationConfig(temperature=1.0),
        thresholds=thresholds,
    )
    assert rag_verdict.score > 0.94
    assert rag_verdict.label == 1
    assert rag_verdict.band == "phishing"
    assert rag_verdict.valid_json is True
    assert rag_verdict.evidence_citations == ("brand:paypal",)
    assert rag_verdict.rejected_citations == ("brand:invented_hallucination",)
    assert rag_verdict.citation_faithful is False

    # Suspicious middle band (~0.40 score between 0.35 and 0.60)
    cb_verdict = score_and_explain(
        card,
        evidence=None,
        backend=backend,
        adapter_name="closed_book",
        detector_mode="closed_book_ft",
        calibration=CalibrationConfig(temperature=1.0),
        thresholds=thresholds,
    )
    assert 0.35 <= cb_verdict.score < 0.60
    assert cb_verdict.label == 0
    assert cb_verdict.band == "suspicious"
    assert cb_verdict.citation_faithful is True

    # Benign band + malformed JSON handled gracefully without crashing
    base_verdict = score_and_explain(
        card,
        evidence=evidence,
        backend=backend,
        adapter_name="base",
        detector_mode="base_rag",
        calibration=CalibrationConfig(temperature=1.0),
        thresholds=thresholds,
    )
    assert base_verdict.score < 0.1
    assert base_verdict.band == "benign"
    assert base_verdict.display_label == BENIGN_DISPLAY_LABEL
    assert base_verdict.valid_json is False
    assert base_verdict.citation_faithful is False
    assert backend.adapter_history == ["rag", "closed_book", "base"]

    # Inline hallucinated evidence ID inside rationale text is caught even when evidence_citations is empty
    inline_backend = _FakeSlmBackend(
        {
            "rag": SlmGeneration(
                phishing_logit=2.5,
                benign_logit=0.0,
                raw_json_text=json.dumps(
                    {
                        "verdict": "phishing",
                        "rationale": "Matches brand:hallucinated_inline on unofficial host.",
                        "evidence_citations": [],
                        "dom_signals": [],
                    }
                ),
                adapter_name="rag",
            )
        }
    )
    inline_verdict = score_and_explain(
        card,
        evidence=evidence,
        backend=inline_backend,
        adapter_name="rag",
        detector_mode="rag_ft",
    )
    assert inline_verdict.valid_json is True
    assert inline_verdict.citation_faithful is False
    assert "brand:hallucinated_inline" in inline_verdict.rejected_citations


def test_calibrate_temperature_reduces_overconfident_nll():
    rng = np.random.default_rng(42)
    labels = np.array([0, 1] * 50, dtype=np.int8)
    # Overconfident raw logits (scale 6x too large with ~15% noise)
    raw_diffs = np.where(labels == 1, 6.0, -6.0)
    flip = rng.random(len(labels)) < 0.15
    raw_diffs = np.where(flip, -raw_diffs, raw_diffs)

    temp = calibrate_temperature(raw_diffs, labels)
    assert temp > 1.5
    assert temp <= 10.0


def test_train_lora_adapter_dry_run_validates_config_and_writes_plan(tmp_path: Path):
    card = extract_dom_card("https://example.org/login", "<html><body><p>Hello</p></body></html>")
    examples = build_sft_dataset(
        [{"sample_id": "s1", "label": 0, "leakage_group": "example.org", "dom_card": card}],
        store=None,
        mode="closed_book",
    )
    config = QloraTrainConfig(
        base_model_id=DEFAULT_BASE_MODEL,
        mode="closed_book",
        output_dir=tmp_path / "adapter-closed-book",
        dry_run=True,
    )
    summary = train_lora_adapter(examples, config)
    assert summary["dry_run"] is True
    assert summary["mode"] == "closed_book"
    assert summary["example_count"] == 1
    assert (tmp_path / "adapter-closed-book" / "train-plan.json").exists()
    assert (tmp_path / "adapter-closed-book" / "sft-train.jsonl").exists()

    with pytest.raises(ValueError, match="mode mismatch"):
        train_lora_adapter(
            examples,
            QloraTrainConfig(mode="rag", output_dir=tmp_path / "mismatch", dry_run=True),
        )
