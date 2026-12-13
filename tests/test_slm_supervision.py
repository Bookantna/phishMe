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
