from __future__ import annotations

from phishme.slm.prompts import (
    CLOSED_BOOK_SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
    VERDICT_JSON_PREFIX,
    build_messages,
)
from phishme.slm.runtime import (
    DEFAULT_BASE_MODEL,
    TRAIN_PLAN_SCHEMA,
    PeftSlmBackend,
    QloraTrainConfig,
    train_lora_adapter,
)
from phishme.slm.supervision import (
    SftExample,
    SftMode,
    TeacherRewriter,
    build_deterministic_rationale,
    build_sft_dataset,
)
from phishme.slm.verdict import (
    BENIGN_DISPLAY_LABEL,
    PHISHING_DISPLAY_LABEL,
    SUSPICIOUS_DISPLAY_LABEL,
    VERDICT_SCHEMA,
    CalibrationConfig,
    SlmBackend,
    SlmGeneration,
    Verdict,
    VerdictBand,
    VerdictThresholds,
    calibrate_temperature,
    calibrated_probability,
    parse_generation_to_verdict,
    score_and_explain,
)

__all__ = [
    "BENIGN_DISPLAY_LABEL",
    "CLOSED_BOOK_SYSTEM_PROMPT",
    "DEFAULT_BASE_MODEL",
    "PHISHING_DISPLAY_LABEL",
    "RAG_SYSTEM_PROMPT",
    "SUSPICIOUS_DISPLAY_LABEL",
    "TRAIN_PLAN_SCHEMA",
    "VERDICT_JSON_PREFIX",
    "VERDICT_SCHEMA",
    "CalibrationConfig",
    "PeftSlmBackend",
    "QloraTrainConfig",
    "SftExample",
    "SftMode",
    "SlmBackend",
    "SlmGeneration",
    "TeacherRewriter",
    "Verdict",
    "VerdictBand",
    "VerdictThresholds",
    "build_deterministic_rationale",
    "build_messages",
    "build_sft_dataset",
    "calibrate_temperature",
    "calibrated_probability",
    "parse_generation_to_verdict",
    "score_and_explain",
    "train_lora_adapter",
]
