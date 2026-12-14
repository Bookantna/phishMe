from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy.optimize import minimize_scalar

from phishme.dom_card import DistilledDomCard
from phishme.rag.store import RetrievalBundle
from phishme.slm.prompts import build_messages, resolve_prompt_budget

VERDICT_SCHEMA = "phishme-verdict-v4"
BENIGN_DISPLAY_LABEL = "No phishing signal detected"
SUSPICIOUS_DISPLAY_LABEL = "Suspicious — verify before interacting"
PHISHING_DISPLAY_LABEL = "Possible phishing"
_INLINE_EVIDENCE_ID_RE = re.compile(r"\b(?:brand:[a-z0-9][a-z0-9_-]{1,62}|prec:[a-f0-9]{8,32})\b")

VerdictBand = Literal["phishing", "suspicious", "benign"]


@dataclass(frozen=True)
class CalibrationConfig:
    """Validation-fitted scalar temperature for logit-to-probability calibration."""

    temperature: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0.0
        ):
            raise ValueError("temperature must be a positive finite number")


@dataclass(frozen=True)
class VerdictThresholds:
    """Operating thresholds separating benign, suspicious, and phishing Verdict Bands."""

    phishing: float = 0.5
    suspicious: float = 0.25

    def __post_init__(self) -> None:
        for name, val in (("phishing", self.phishing), ("suspicious", self.suspicious)):
            if isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} threshold must be finite and in [0, 1]")
        if self.suspicious > self.phishing:
            raise ValueError("suspicious threshold must not exceed phishing threshold")

    @classmethod
    def from_phishing_threshold(cls, phishing_threshold: float) -> VerdictThresholds:
        phish = float(phishing_threshold)
        susp = max(0.05, min(phish, round(0.5 * phish, 4)))
        return cls(phishing=phish, suspicious=susp)


@dataclass(frozen=True)
class SlmGeneration:
    """Raw output from an SlmBackend adapter at constrained verdict-token position."""

    phishing_logit: float
    benign_logit: float
    raw_json_text: str
    adapter_name: str
    latency_ms: float = 0.0


@runtime_checkable
class SlmBackend(Protocol):
    """Adapter interface for a generative small language model with hot-swappable LoRA adapters."""

    model_id: str
    active_adapter: str

    def set_adapter(self, adapter_name: str) -> None:
        """Switch the active LoRA adapter ('base', 'closed_book', 'rag')."""

    def generate_verdict(
        self,
        messages: tuple[dict[str, str], dict[str, str]],
        *,
        adapter_name: str,
        max_new_tokens: int = 192,
    ) -> SlmGeneration:
        """Return constrained verdict-token logits and the generated JSON rationale."""


@dataclass(frozen=True)
class Verdict:
    """Calibrated phishing Verdict with verified Grounded Rationale and Evidence Citations."""

    schema: str
    score: float
    label: int
    band: VerdictBand
    display_label: str
    rationale: str
    evidence_citations: tuple[str, ...]
    rejected_citations: tuple[str, ...]
    dom_signals: tuple[str, ...]
    valid_json: bool
    citation_faithful: bool
    detector_mode: str
    model_id: str
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "score": round(float(self.score), 6),
            "label": self.label,
            "band": self.band,
            "display_label": self.display_label,
            "rationale": self.rationale,
            "evidence_citations": list(self.evidence_citations),
            "rejected_citations": list(self.rejected_citations),
            "dom_signals": list(self.dom_signals),
            "valid_json": self.valid_json,
            "citation_faithful": self.citation_faithful,
            "detector_mode": self.detector_mode,
            "model_id": self.model_id,
            "latency_ms": round(float(self.latency_ms), 2),
        }


def calibrated_probability(
    phishing_logit: float,
    benign_logit: float,
    *,
    temperature: float = 1.0,
) -> float:
    """Compute calibrated two-class softmax probability p(phishing) from verdict-token logits."""
    if not math.isfinite(phishing_logit) or not math.isfinite(benign_logit):
        raise ValueError("verdict logits must be finite")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive and finite")
    scaled = (float(phishing_logit) - float(benign_logit)) / float(temperature)
    if scaled >= 0.0:
        exp_neg = math.exp(-scaled)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(scaled)
    return exp_pos / (1.0 + exp_pos)


def calibrate_temperature(logit_diffs: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T in [0.1, 10.0] minimizing validation binary cross-entropy."""
    diffs = np.asarray(logit_diffs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if diffs.size == 0 or diffs.size != y.size:
        raise ValueError("logit_diffs and labels must be non-empty and equal length")
    if not np.all(np.isfinite(diffs)):
        raise ValueError("logit_diffs must be finite")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("labels must contain only 0 and 1")

    def nll(temp: float) -> float:
        scaled = np.clip(diffs / temp, -40.0, 40.0)
        # Numerically stable binary log-loss: log(1 + exp(z)) - y*z
        loss = np.logaddexp(0.0, scaled) - y * scaled
        return float(np.mean(loss))

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(np.clip(float(result.x), 0.1, 10.0))


def score_and_explain(
    card: DistilledDomCard,
    *,
    evidence: RetrievalBundle | None,
    backend: SlmBackend,
    adapter_name: str,
    detector_mode: str,
    calibration: CalibrationConfig = CalibrationConfig(),
    thresholds: VerdictThresholds = VerdictThresholds(),
    max_new_tokens: int = 192,
) -> Verdict:
    """Score a DistilledDomCard via constrained verdict logits and validate its Grounded Rationale."""
    messages = build_messages(card, evidence, budget=resolve_prompt_budget(backend, adapter_name))
    gen = backend.generate_verdict(messages, adapter_name=adapter_name, max_new_tokens=max_new_tokens)
    return parse_generation_to_verdict(
        gen,
        evidence=evidence,
        detector_mode=detector_mode,
        model_id=backend.model_id,
        calibration=calibration,
        thresholds=thresholds,
    )


def parse_generation_to_verdict(
    gen: SlmGeneration,
    *,
    evidence: RetrievalBundle | None,
    detector_mode: str,
    model_id: str,
    calibration: CalibrationConfig = CalibrationConfig(),
    thresholds: VerdictThresholds = VerdictThresholds(),
) -> Verdict:
    """Convert raw constrained-logit SlmGeneration into a calibrated, citation-verified Verdict."""
    score = calibrated_probability(
        gen.phishing_logit,
        gen.benign_logit,
        temperature=calibration.temperature,
    )
    label = 1 if score >= thresholds.phishing else 0
    if score >= thresholds.phishing:
        band: VerdictBand = "phishing"
        display_label = PHISHING_DISPLAY_LABEL
    elif score >= thresholds.suspicious:
        band = "suspicious"
        display_label = SUSPICIOUS_DISPLAY_LABEL
    else:
        band = "benign"
        display_label = BENIGN_DISPLAY_LABEL

    valid_ids = evidence.valid_evidence_ids() if evidence is not None else frozenset()
    parsed, valid_json = _parse_json_object(gen.raw_json_text)

    if valid_json and parsed is not None:
        rationale = str(parsed["rationale"]).strip()[:600]
        raw_cites = parsed["evidence_citations"]
        accepted: list[str] = []
        rejected: list[str] = []
        for item in raw_cites:
            cid = item.strip()
            if not cid:
                continue
            if cid in valid_ids:
                if cid not in accepted:
                    accepted.append(cid)
            elif cid not in rejected:
                rejected.append(cid)

        # Also catch hallucinated inline evidence IDs mentioned directly inside rationale prose
        for inline_id in _INLINE_EVIDENCE_ID_RE.findall(rationale):
            if inline_id not in valid_ids and inline_id not in rejected:
                rejected.append(inline_id)

        raw_signals = parsed.get("dom_signals", [])
        signals = (
            tuple(dict.fromkeys(str(s).strip() for s in raw_signals if isinstance(s, str) and s.strip()))
            if isinstance(raw_signals, list)
            else ()
        )
        citation_faithful = len(rejected) == 0
    else:
        rationale = _fallback_rationale(band)
        accepted = []
        rejected = []
        signals = ()
        citation_faithful = False

    return Verdict(
        schema=VERDICT_SCHEMA,
        score=score,
        label=label,
        band=band,
        display_label=display_label,
        rationale=rationale,
        evidence_citations=tuple(accepted),
        rejected_citations=tuple(rejected),
        dom_signals=signals,
        valid_json=valid_json,
        citation_faithful=citation_faithful,
        detector_mode=detector_mode,
        model_id=model_id,
        latency_ms=float(gen.latency_ms),
    )


def _parse_json_object(raw: str) -> tuple[dict[str, Any] | None, bool]:
    text = (raw or "").strip()
    if not text:
        return None, False
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, False
    candidate = text[start : end + 1]
    try:
        loaded = json.loads(candidate)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(loaded, dict):
        return None, False
    if loaded.get("verdict") not in ("phishing", "benign"):
        return None, False
    rationale = loaded.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        return None, False
    cites = loaded.get("evidence_citations")
    if not isinstance(cites, list) or not all(isinstance(item, str) for item in cites):
        return None, False
    return loaded, True


def _fallback_rationale(band: VerdictBand) -> str:
    if band == "phishing":
        return "Model verdict logits crossed the phishing threshold; structured rationale could not be parsed."
    if band == "suspicious":
        return "Model verdict logits fell in the suspicious band; verify the address independently."
    return "No phishing signal detected by model verdict logits."
