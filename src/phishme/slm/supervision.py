from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from phishme.dom_card import DistilledDomCard
from phishme.rag.brands import BrandMatch
from phishme.rag.store import EvidenceStore, PrecedentMatch, RetrievalBundle
from phishme.slm.prompts import PromptBudget, fit_messages

SftMode = Literal["closed_book", "rag"]
EvidenceMode = Literal["closed_book", "natural", "competing", "dropped_empty", "dropped_distractor"]


@runtime_checkable
class TeacherRewriter(Protocol):
    """Optional pluggable teacher hook that rewrites a deterministic draft rationale."""

    def rewrite(
        self,
        card: DistilledDomCard,
        evidence: RetrievalBundle | None,
        draft: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a rewritten target payload; verified for label & citation faithfulness before use."""


@dataclass(frozen=True)
class SftExample:
    """Single verified SFT training/validation example for closed-book or RAG LoRA fine-tuning."""

    sample_id: str
    label: int
    mode: SftMode
    leakage_group: str
    retrieval_dropped: bool
    valid_evidence_ids: tuple[str, ...]
    messages: tuple[dict[str, str], ...]
    target_payload: dict[str, Any]
    evidence_mode: EvidenceMode = "natural"
    prompt_render_level: int = 0
    prompt_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "mode": self.mode,
            "leakage_group": self.leakage_group,
            "retrieval_dropped": self.retrieval_dropped,
            "valid_evidence_ids": list(self.valid_evidence_ids),
            "messages": list(self.messages),
            "target_payload": self.target_payload,
            "evidence_mode": self.evidence_mode,
            "prompt_render_level": self.prompt_render_level,
            "prompt_tokens": self.prompt_tokens,
        }


def build_sft_dataset(
    records: Sequence[Mapping[str, Any]],
    *,
    store: EvidenceStore | None,
    mode: SftMode,
    retrieval_dropout: float = 0.15,
    competing_evidence_rate: float = 0.2,
    seed: int = 42,
    top_k_brands: int = 3,
    top_k_precedents: int = 4,
    teacher_rewriter: TeacherRewriter | None = None,
    prompt_budget: PromptBudget | None = None,
) -> list[SftExample]:
    """Build deterministic SFT examples using LOGO retrieval, Retrieval Dropout, and verified rationales.

    ``competing_evidence_rate`` is the share of retrieved (non-dropped) RAG examples whose Case Precedents
    are rebalanced to the most similar supporting *and* contradicting precedents, so the precedent vote is
    uninformative and the label has to be decided from the page's own signals. ``prompt_budget`` renders
    every prompt at the same token budget used at inference; an example that cannot fit raises ValueError.
    """
    if mode not in ("closed_book", "rag"):
        raise ValueError(f"unsupported SFT mode: {mode!r}")
    if mode == "rag" and store is None:
        raise ValueError("mode='rag' requires an EvidenceStore")
    if not (0.0 <= retrieval_dropout <= 1.0):
        raise ValueError("retrieval_dropout must be between 0.0 and 1.0")
    if not (0.0 <= competing_evidence_rate <= 1.0):
        raise ValueError("competing_evidence_rate must be between 0.0 and 1.0")

    rng = random.Random(seed)
    examples: list[SftExample] = []
    # Pre-index opposite-label distractor records for RAFT distractor resilience
    benign_cards = [
        (
            str(r["sample_id"]),
            str(r.get("leakage_group") or r.get("group") or ""),
            r["dom_card"] if isinstance(r["dom_card"], DistilledDomCard) else DistilledDomCard.from_dict(r["dom_card"]),
        )
        for r in records
        if int(r["label"]) == 0
    ]
    phish_cards = [
        (
            str(r["sample_id"]),
            str(r.get("leakage_group") or r.get("group") or ""),
            r["dom_card"] if isinstance(r["dom_card"], DistilledDomCard) else DistilledDomCard.from_dict(r["dom_card"]),
        )
        for r in records
        if int(r["label"]) == 1
    ]

    for row in records:
        sample_id = str(row["sample_id"]).strip()
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"invalid label {label!r} for {sample_id!r}")
        raw_card = row["dom_card"]
        card = raw_card if isinstance(raw_card, DistilledDomCard) else DistilledDomCard.from_dict(raw_card)
        leakage_group = str(row.get("leakage_group") or row.get("group") or card.registrable_domain).strip()

        evidence: RetrievalBundle | None = None
        dropped = False
        evidence_mode: EvidenceMode = "closed_book"
        if mode == "rag":
            assert store is not None
            evidence_mode = "natural"
            if retrieval_dropout > 0.0 and rng.random() < retrieval_dropout:
                dropped = True
                evidence_mode = "dropped_empty"
                # Alternate between empty retrieval and an irrelevant opposite-label distractor
                distractor_pool = benign_cards if label == 1 else phish_cards
                eligible = [item for item in distractor_pool if item[1] != leakage_group]
                if eligible and rng.random() < 0.5:
                    d_sid, d_group, d_card = rng.choice(eligible)
                    evidence = store.retrieve(
                        d_card,
                        exclude_leakage_group=leakage_group,
                        allowed_splits=("train",),
                        top_k_brands=0,
                        top_k_precedents=1,
                    )
                    if not evidence.precedent_matches:
                        evidence = RetrievalBundle(brand_matches=(), precedent_matches=())
                    else:
                        # Keep only opposite-label distractors so rationale never cites them as support
                        distractors = tuple(p for p in evidence.precedent_matches if p.label != label)
                        evidence = RetrievalBundle(brand_matches=(), precedent_matches=distractors)
                        if distractors:
                            evidence_mode = "dropped_distractor"
                    _ = d_sid, d_group
                else:
                    evidence = RetrievalBundle(brand_matches=(), precedent_matches=())
            elif competing_evidence_rate > 0.0 and rng.random() < competing_evidence_rate:
                pool = store.retrieve(
                    card,
                    exclude_leakage_group=leakage_group,
                    allowed_splits=("train",),
                    top_k_brands=top_k_brands,
                    top_k_precedents=top_k_precedents * 4,
                )
                competing = _competing_precedents(pool.precedent_matches, label=label, k=top_k_precedents)
                if competing is None:
                    # No contradicting precedent is retrievable for this page: keep natural retrieval.
                    competing = pool.precedent_matches[:top_k_precedents]
                else:
                    evidence_mode = "competing"
                evidence = RetrievalBundle(brand_matches=pool.brand_matches, precedent_matches=competing)
            else:
                evidence = store.retrieve(
                    card,
                    exclude_leakage_group=leakage_group,
                    allowed_splits=("train",),
                    top_k_brands=top_k_brands,
                    top_k_precedents=top_k_precedents,
                )

        valid_ids = tuple(sorted(evidence.valid_evidence_ids())) if evidence is not None else ()
        draft = build_deterministic_rationale(card, label=label, evidence=evidence)
        final_target = _maybe_apply_teacher(
            teacher_rewriter=teacher_rewriter,
            card=card,
            evidence=evidence,
            draft=draft,
            expected_verdict="phishing" if label == 1 else "benign",
            valid_evidence_ids=frozenset(valid_ids),
        )

        fitted = fit_messages(card, evidence, budget=prompt_budget)
        if not fitted.within_budget:
            raise ValueError(
                f"prompt for {sample_id!r} needs {fitted.prompt_tokens} tokens even at the smallest render level; "
                f"raise max_seq_length (prompt budget {prompt_budget.max_prompt_tokens if prompt_budget else None})"
            )
        sys_msg, user_msg = fitted.messages
        assistant_json = json.dumps(final_target, ensure_ascii=False, separators=(", ", ": "))
        # Ensure canonical prefix `{"verdict": "` for constrained logit scoring alignment
        if not assistant_json.startswith('{"verdict": "'):
            ordered = {
                "verdict": final_target["verdict"],
                "rationale": final_target["rationale"],
                "evidence_citations": final_target["evidence_citations"],
                "dom_signals": final_target["dom_signals"],
            }
            assistant_json = json.dumps(ordered, ensure_ascii=False, separators=(", ", ": "))
            final_target = ordered

        examples.append(
            SftExample(
                sample_id=sample_id,
                label=label,
                mode=mode,
                leakage_group=leakage_group,
                retrieval_dropped=dropped,
                valid_evidence_ids=valid_ids,
                messages=(sys_msg, user_msg, {"role": "assistant", "content": assistant_json}),
                target_payload=final_target,
                evidence_mode=evidence_mode,
                prompt_render_level=fitted.render_level,
                prompt_tokens=fitted.prompt_tokens,
            )
        )

    return examples


def _competing_precedents(
    pool: Sequence[PrecedentMatch],
    *,
    label: int,
    k: int,
) -> tuple[PrecedentMatch, ...] | None:
    """Most similar supporting and contradicting precedents in equal measure, in retrieval order.

    Returns None when the pool has no contradicting precedent, so callers keep natural retrieval.
    """
    if k <= 0:
        return None
    supporting = [p for p in pool if p.label == label]
    conflicting = [p for p in pool if p.label != label]
    if not conflicting:
        return None
    n_conflicting = min(len(conflicting), max(1, k // 2))
    n_supporting = min(len(supporting), k - n_conflicting)
    chosen = {p.precedent_id for p in (*conflicting[:n_conflicting], *supporting[:n_supporting])}
    return tuple(p for p in pool if p.precedent_id in chosen)


_MAX_RATIONALE_CHARS = 560


def build_deterministic_rationale(
    card: DistilledDomCard,
    *,
    label: int,
    evidence: RetrievalBundle | None,
) -> dict[str, Any]:
    """Synthesize a truthful, verified Grounded Rationale from observed DOM signals and retrieved evidence.

    Supporting evidence is cited. When retrieved evidence points the other way, one extra sentence names
    the strongest contradicting item and the observable fact that outweighs it, so the model is trained on
    rejecting misleading evidence instead of only ever seeing evidence that agrees with the label.
    """
    verdict = "phishing" if label == 1 else "benign"
    dom_signals = _observed_dom_signals(card)
    citations: list[str] = []
    reasons: list[str] = []
    support_brands, conflict_brands = _split_brand_evidence(evidence, label)
    support_precs, conflict_precs = _split_precedent_evidence(evidence, label)

    if label == 1:
        if support_brands:
            top_brand = support_brands[0]
            citations.append(top_brand.brand_id)
            reasons.append(
                f"Page resembles {top_brand.brand_name} ({top_brand.brand_id}) on unofficial domain "
                f"'{card.registrable_domain or card.url_host}'."
            )
        if support_precs:
            top_prec = support_precs[0]
            citations.append(top_prec.precedent_id)
            reasons.append(f"Structure aligns with phishing precedent {top_prec.precedent_id}.")
        if dom_signals:
            reasons.append(f"Observed credential/deception signals: {', '.join(dom_signals[:4])}.")
        if not reasons:
            reasons.append(
                f"Page on '{card.registrable_domain or card.url_host}' exhibits phishing characteristics "
                "without verified brand ownership."
            )
        conflict = _phishing_conflict_reason(conflict_brands, conflict_precs, support_brands, dom_signals)
    else:
        if support_brands:
            top_owner = support_brands[0]
            citations.append(top_owner.brand_id)
            reasons.append(
                f"Domain '{card.registrable_domain}' matches official {top_owner.brand_name} "
                f"registry ownership ({top_owner.brand_id})."
            )
        if support_precs:
            top_prec = support_precs[0]
            citations.append(top_prec.precedent_id)
            reasons.append(f"Page matches benign precedent {top_prec.precedent_id}.")
        if not reasons:
            if dom_signals:
                reasons.append(
                    f"No brand impersonation or deceptive submission evidence found despite structural signals "
                    f"({', '.join(dom_signals[:3])})."
                )
            else:
                reasons.append(
                    f"Page on '{card.registrable_domain or card.url_host}' shows normal structure with no "
                    "phishing or brand-mismatch indicators."
                )
        conflict = _benign_conflict_reason(card, conflict_brands, conflict_precs, support_brands)

    if conflict:
        reasons.append(conflict)
    while len(" ".join(reasons)) > _MAX_RATIONALE_CHARS and len(reasons) > 1:
        reasons.pop(-2 if conflict and len(reasons) > 2 else -1)

    return {
        "verdict": verdict,
        "rationale": " ".join(reasons),
        "evidence_citations": list(dict.fromkeys(citations)),
        "dom_signals": dom_signals,
    }


def _split_brand_evidence(
    evidence: RetrievalBundle | None,
    label: int,
) -> tuple[list[BrandMatch], list[BrandMatch]]:
    if evidence is None:
        return [], []
    owners = [m for m in evidence.brand_matches if m.relation == "official_owner"]
    impersonated = [m for m in evidence.brand_matches if m.relation == "impersonation_candidate"]
    return (impersonated, owners) if label == 1 else (owners, impersonated)


def _split_precedent_evidence(
    evidence: RetrievalBundle | None,
    label: int,
) -> tuple[list[PrecedentMatch], list[PrecedentMatch]]:
    if evidence is None:
        return [], []
    supporting = [p for p in evidence.precedent_matches if p.label == label]
    conflicting = [p for p in evidence.precedent_matches if p.label != label]
    return supporting, conflicting


def _phishing_conflict_reason(
    conflict_brands: Sequence[BrandMatch],
    conflict_precs: Sequence[PrecedentMatch],
    support_brands: Sequence[BrandMatch],
    dom_signals: Sequence[str],
) -> str | None:
    if conflict_brands:
        owner = conflict_brands[0]
        return (
            f"Hosting on a domain registered to {owner.brand_name} ({owner.brand_id}) does not make this "
            "page legitimate."
        )
    if not conflict_precs:
        return None
    prec_id = conflict_precs[0].precedent_id
    if dom_signals:
        return f"Benign precedent {prec_id} is outweighed by this page's own signals ({', '.join(dom_signals[:2])})."
    if support_brands:
        return f"Benign precedent {prec_id} is outweighed by the {support_brands[0].brand_name} domain mismatch."
    return f"Benign precedent {prec_id} shares surface content only and does not establish legitimacy."


def _benign_conflict_reason(
    card: DistilledDomCard,
    conflict_brands: Sequence[BrandMatch],
    conflict_precs: Sequence[PrecedentMatch],
    support_brands: Sequence[BrandMatch],
) -> str | None:
    if not conflict_brands and not conflict_precs:
        return None
    flags = card.structural_flags
    collects_credentials = bool(
        flags.get("has_password_field") or flags.get("external_form_submit") or "otp" in card.input_types
    )
    if not collects_credentials:
        because = ": the page collects no credentials and submits no forms to another domain"
    elif support_brands:
        because = f": the domain is officially registered to {support_brands[0].brand_name}"
    else:
        because = ""
    if conflict_brands:
        brand = conflict_brands[0]
        return f"Reference to {brand.brand_name} ({brand.brand_id}) is not impersonation{because}."
    return f"Phishing precedent {conflict_precs[0].precedent_id} is not decisive{because}."


def _observed_dom_signals(card: DistilledDomCard) -> list[str]:
    signals: list[str] = []
    flags = card.structural_flags
    if flags.get("external_form_submit"):
        signals.append("external_form_submit")
    if flags.get("has_password_field"):
        signals.append("has_password_field")
    if "otp" in card.input_types:
        signals.append("otp_input")
    if flags.get("has_hidden_fields"):
        signals.append("has_hidden_fields")
    if flags.get("is_domain_ip"):
        signals.append("ip_literal_host")
    if not flags.get("is_https"):
        signals.append("non_https")
    if flags.get("subdomain_count", 0) >= 2:
        signals.append("deep_subdomains")
    if card.canonical_domain and card.registrable_domain and card.canonical_domain != card.registrable_domain:
        signals.append("canonical_domain_mismatch")
    return signals


def _maybe_apply_teacher(
    *,
    teacher_rewriter: TeacherRewriter | None,
    card: DistilledDomCard,
    evidence: RetrievalBundle | None,
    draft: dict[str, Any],
    expected_verdict: str,
    valid_evidence_ids: frozenset[str],
) -> dict[str, Any]:
    if teacher_rewriter is None:
        return draft
    try:
        rewritten = teacher_rewriter.rewrite(card, evidence, dict(draft))
    except (OSError, RuntimeError, TypeError, ValueError):
        return draft
    if not isinstance(rewritten, Mapping):
        return draft
    if rewritten.get("verdict") != expected_verdict:
        return draft
    rationale = rewritten.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 600:
        return draft
    raw_cites = rewritten.get("evidence_citations", [])
    if not isinstance(raw_cites, list) or not all(isinstance(c, str) for c in raw_cites):
        return draft
    if not set(raw_cites).issubset(valid_evidence_ids):
        return draft
    raw_signals = rewritten.get("dom_signals", draft["dom_signals"])
    if not isinstance(raw_signals, list) or not all(isinstance(s, str) for s in raw_signals):
        return draft
    return {
        "verdict": expected_verdict,
        "rationale": rationale.strip(),
        "evidence_citations": list(dict.fromkeys(raw_cites)),
        "dom_signals": list(dict.fromkeys(raw_signals)),
    }
