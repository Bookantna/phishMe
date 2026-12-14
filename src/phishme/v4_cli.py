from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path
from typing import Any

import joblib

from phishme import phresh, train
from phishme.rag import (
    BgeSmallEmbedder,
    BrandRegistry,
    Embedder,
    EvidenceStore,
    HashingEmbedder,
    audit_zero_leakage,
)
from phishme.slm import (
    DEFAULT_BASE_MODEL,
    CalibrationConfig,
    PeftSlmBackend,
    QloraTrainConfig,
    SftMode,
    SlmBackend,
    VerdictThresholds,
    build_sft_dataset,
    train_lora_adapter,
)
from phishme.slm.runtime import load_tokenizer, make_prompt_budget
from phishme.v4_eval import (
    MockSlmBackend,
    load_phishpedia_v4_rows,
    load_v4_splits,
    prepare_v4_splits,
    run_comparison_ladder,
    save_v4_splits,
    splits_to_linear_frame,
    train_v4_linear_baseline,
)


def register_v4_subcommands(subparsers: Any) -> None:
    """Attach V4 CLI commands to the main argparse subparsers without touching V3 commands."""
    brand_val = subparsers.add_parser(
        "v4-brand-validate",
        help="validate the offline Brand Registry and print summary JSON",
    )
    brand_val.add_argument(
        "--brand-registry", type=Path, default=None, help="optional custom brand_registry.json"
    )
    brand_val.set_defaults(func=_cmd_v4_brand_validate)

    prep = subparsers.add_parser(
        "v4-prepare",
        help="prepare Leakage-Group-safe V4 train/validation/test splits with Distilled DOM Cards",
    )
    prep.add_argument("--records", type=Path, default=None, help="input JSONL of canonical url/html/label records")
    prep.add_argument("--phresh-limit", type=int, default=None, help="stream bounded rows from pinned PhreshPhish")
    prep.add_argument("--phish-zip", type=Path, default=None, help="optional PhishPedia phishing ZIP augmentation")
    prep.add_argument("--benign-zip", type=Path, default=None, help="optional PhishPedia benign ZIP augmentation")
    prep.add_argument("--output", required=True, type=Path, help="directory for V4 split JSONLs and manifest")
    prep.add_argument("--train-limit", type=int, default=None, help="optional stratified train budget cap")
    prep.add_argument("--val-limit", type=int, default=None, help="optional stratified validation budget cap")
    prep.add_argument("--test-limit", type=int, default=None, help="optional stratified test budget cap")
    prep.add_argument("--seed", type=int, default=42, help="split seed")
    prep.set_defaults(func=_cmd_v4_prepare)

    idx = subparsers.add_parser(
        "v4-index",
        help="build the read-only Dual Evidence Store from V4 train split only and run zero-leakage audit",
    )
    idx.add_argument("--splits-dir", required=True, type=Path, help="directory from v4-prepare")
    idx.add_argument("--output", required=True, type=Path, help="directory for Evidence Store files")
    idx.add_argument("--embedder", choices=("bge", "hashing"), default="bge", help="CPU embedder backend")
    idx.add_argument(
        "--brand-registry", type=Path, default=None, help="optional custom brand_registry.json"
    )
    idx.set_defaults(func=_cmd_v4_index)

    tr = subparsers.add_parser(
        "v4-train",
        help="train Linear Baseline + closed-book and RAG-aware LoRA adapters on V4 splits",
    )
    tr.add_argument("--splits-dir", required=True, type=Path, help="directory from v4-prepare")
    tr.add_argument("--store-dir", required=True, type=Path, help="directory from v4-index")
    tr.add_argument("--output", required=True, type=Path, help="directory for V4 model artifacts")
    tr.add_argument("--mode", choices=("both", "closed_book", "rag"), default="both", help="adapters to train")
    tr.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face base SLM ID")
    tr.add_argument("--embedder", choices=("bge", "hashing"), default="bge", help="CPU embedder matching store")
    tr.add_argument("--retrieval-dropout", type=float, default=0.15, help="RAFT Retrieval Dropout rate")
    tr.add_argument(
        "--competing-evidence-rate",
        type=float,
        default=0.2,
        help="share of retrieved RAG examples rebalanced to equal supporting and contradicting precedents",
    )
    tr.add_argument(
        "--verdict-loss-weight",
        type=float,
        default=5.0,
        help="loss weight of the scored verdict token relative to rationale tokens (prompt tokens weigh 0)",
    )
    tr.add_argument(
        "--completion-token-reserve",
        type=int,
        default=320,
        help="tokens reserved for the JSON answer; the prompt budget is max-seq-length minus this",
    )
    tr.add_argument("--epochs", type=int, default=2, help="QLoRA training epochs")
    tr.add_argument("--batch-size", type=int, default=2, help="per-device QLoRA micro-batch size")
    tr.add_argument("--grad-accum", type=int, default=8, help="gradient accumulation steps")
    tr.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="max QLoRA sequence length; prompts are shrunk to fit, answers are never truncated",
    )
    tr.add_argument("--seed", type=int, default=42, help="training seed")
    tr.add_argument("--dry-run", action="store_true", help="export SFT datasets and train plans without GPU")
    tr.set_defaults(func=_cmd_v4_train)

    ev = subparsers.add_parser(
        "v4-eval",
        help="evaluate all four Comparison Ladder rungs under Four-Pillar V4 gates",
    )
    ev.add_argument("--splits-dir", required=True, type=Path, help="directory from v4-prepare")
    ev.add_argument("--store-dir", required=True, type=Path, help="directory from v4-index")
    ev.add_argument("--artifacts-dir", required=True, type=Path, help="directory from v4-train")
    ev.add_argument("--output", required=True, type=Path, help="directory for v4-comparison-report.json")
    ev.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face base SLM ID")
    ev.add_argument("--embedder", choices=("bge", "hashing"), default="bge", help="CPU embedder matching store")
    ev.add_argument("--phishlang-csv", type=Path, default=None, help="optional frozen PhishLang predictions CSV")
    ev.add_argument("--resamples", type=int, default=10000, help="paired bootstrap resamples")
    ev.add_argument("--seed", type=int, default=42, help="evaluation seed")
    ev.add_argument("--eval-batch-size", type=int, default=1, help="GPU evaluation batch size (interactive latency still measured at batch=1)")
    ev.add_argument("--resume", action="store_true", help="checkpoint each rung and resume completed rungs")
    ev.add_argument("--mock-backend", action="store_true", help="use deterministic CPU mock backend for smoke runs")
    ev.set_defaults(func=_cmd_v4_eval)

    srv = subparsers.add_parser(
        "v4-serve",
        help="start the hardened 127.0.0.1 FastAPI inference and RAG service",
    )
    srv.add_argument("--store-dir", required=True, type=Path, help="directory from v4-index")
    srv.add_argument("--artifacts-dir", type=Path, default=None, help="directory from v4-train (LoRA adapters)")
    srv.add_argument(
        "--calibration-file",
        type=Path,
        default=None,
        help="optional v4-calibration.json from v4-eval for validation-fitted temperature & thresholds",
    )
    srv.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face base SLM ID")
    srv.add_argument("--embedder", choices=("bge", "hashing"), default="bge", help="CPU embedder matching store")
    srv.add_argument("--host", default="127.0.0.1", help="loopback bind host (must be 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8765, help="local port")
    srv.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="file containing/receiving the bearer token (or set PHISHME_V4_TOKEN env var)",
    )
    srv.add_argument(
        "--allowed-origin",
        action="append",
        default=[],
        help="allowed chrome-extension://<id> origin (required for browser extension access)",
    )
    srv.add_argument("--mock-backend", action="store_true", help="serve using deterministic offline mock backend")
    srv.set_defaults(func=_cmd_v4_serve)


def _make_embedder(kind: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder(dimension=256)
    return BgeSmallEmbedder()


def _discover_adapter_paths(artifacts_dir: Path | None) -> dict[str, Path]:
    if artifacts_dir is None:
        return {}
    adapter_paths: dict[str, Path] = {}
    for name, subdir in (("closed_book", "adapter-closed-book"), ("rag", "adapter-rag")):
        nested = artifacts_dir / subdir / subdir
        direct = artifacts_dir / subdir
        if (nested / "adapter_config.json").exists():
            adapter_paths[name] = nested
        elif (direct / "adapter_config.json").exists():
            adapter_paths[name] = direct
    return adapter_paths


def _load_serving_calibration(
    calibration_file: Path | None,
    artifacts_dir: Path | None,
) -> tuple[dict[str, CalibrationConfig], dict[str, VerdictThresholds]]:
    candidate = calibration_file
    if candidate is None and artifacts_dir is not None:
        default_path = artifacts_dir / "v4-calibration.json"
        if default_path.exists():
            candidate = default_path
    if candidate is None or not candidate.exists():
        return {}, {}
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    calibrations: dict[str, CalibrationConfig] = {}
    thresholds: dict[str, VerdictThresholds] = {}
    for rung_name, spec in (payload.get("rungs") or {}).items():
        if "temperature" in spec and spec["temperature"] is not None:
            calibrations[rung_name] = CalibrationConfig(temperature=float(spec["temperature"]))
        if "phishing_threshold" in spec and "suspicious_threshold" in spec:
            thresholds[rung_name] = VerdictThresholds(
                phishing=float(spec["phishing_threshold"]),
                suspicious=float(spec["suspicious_threshold"]),
            )
    return calibrations, thresholds


def _resolve_bearer_token(token_file: Path | None, store_dir: Path) -> tuple[str, Path | None]:
    env_token = os.environ.get("PHISHME_V4_TOKEN", "").strip()
    if env_token:
        return env_token, None
    path = token_file or (store_dir / ".v4-token")
    if path.exists():
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing, path
    generated = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generated + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return generated, path


def _cmd_v4_brand_validate(args: argparse.Namespace) -> None:
    registry = (
        BrandRegistry.from_json(args.brand_registry)
        if args.brand_registry
        else BrandRegistry.load_default()
    )
    print(json.dumps(registry.validate(), indent=2, sort_keys=True))


def _cmd_v4_prepare(args: argparse.Namespace) -> None:
    raw_rows: list[dict[str, Any]] = []
    if args.records is not None:
        for line in Path(args.records).read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
    elif args.phresh_limit is not None:
        for split_name in ("train", "test"):
            stream = phresh._load_dataset(
                phresh.PHRESH_DATASET,
                split=split_name,
                revision=phresh.PHRESH_REVISION,
                streaming=True,
            )
            for idx, item in enumerate(stream):
                if idx >= args.phresh_limit:
                    break
                raw_rows.append({**dict(item), "split": split_name})
    else:
        raise ValueError("v4-prepare requires --records JSONL or --phresh-limit")

    if args.phish_zip is not None and args.benign_zip is not None:
        raw_rows.extend(load_phishpedia_v4_rows(args.phish_zip, args.benign_zip))

    splits = prepare_v4_splits(
        raw_rows,
        seed=args.seed,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
    )
    manifest = save_v4_splits(splits, args.output)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def _cmd_v4_index(args: argparse.Namespace) -> None:
    splits = load_v4_splits(args.splits_dir)
    embedder = _make_embedder(args.embedder)
    registry = (
        BrandRegistry.from_json(args.brand_registry)
        if args.brand_registry
        else BrandRegistry.load_default()
    )
    with EvidenceStore.build(
        splits["train"],
        embedder=embedder,
        output_dir=args.output,
        brand_registry=registry,
    ) as store:
        manifest = store.manifest

    val_audit = audit_zero_leakage(args.output, splits["validation"])
    test_audit = audit_zero_leakage(args.output, splits["test"])
    if not (val_audit.passed and test_audit.passed):
        raise RuntimeError(f"zero-leakage audit failed: val={val_audit.details}; test={test_audit.details}")
    print(
        json.dumps(
            {
                "manifest": manifest,
                "zero_leakage_audit": {"validation": val_audit.to_dict(), "test": test_audit.to_dict()},
            },
            indent=2,
            sort_keys=True,
        )
    )


def _cmd_v4_train(args: argparse.Namespace) -> None:
    splits = load_v4_splits(args.splits_dir)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    linear_summary = train_v4_linear_baseline(splits, output_dir=out, seed=args.seed)
    embedder = _make_embedder(args.embedder)
    results: dict[str, Any] = {"linear_baseline": linear_summary}

    with EvidenceStore.open(args.store_dir, embedder=embedder) as store:
        modes: tuple[SftMode, ...] = (
            ("closed_book", "rag")
            if args.mode == "both"
            else (("closed_book",) if args.mode == "closed_book" else ("rag",))
        )
        for mode in modes:
            cfg = QloraTrainConfig(
                output_dir=out / f"adapter-{mode.replace('_', '-')}",
                mode=mode,
                base_model_id=args.base_model,
                epochs=args.epochs,
                per_device_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                max_seq_length=args.max_seq_length,
                completion_token_reserve=args.completion_token_reserve,
                verdict_loss_weight=args.verdict_loss_weight,
                seed=args.seed,
                dry_run=args.dry_run,
            )
            # A dry run must not need the base model tokenizer; real runs always budget prompts.
            prompt_budget = (
                None if args.dry_run else make_prompt_budget(load_tokenizer(args.base_model), cfg.max_prompt_tokens)
            )
            examples = build_sft_dataset(
                splits["train"],
                store=store if mode == "rag" else None,
                mode=mode,
                retrieval_dropout=args.retrieval_dropout if mode == "rag" else 0.0,
                competing_evidence_rate=args.competing_evidence_rate if mode == "rag" else 0.0,
                seed=args.seed,
                prompt_budget=prompt_budget,
            )
            results[mode] = train_lora_adapter(examples, cfg)

    print(json.dumps(results, indent=2, sort_keys=True))


def _cmd_v4_eval(args: argparse.Namespace) -> None:
    splits = load_v4_splits(args.splits_dir)
    artifacts = Path(args.artifacts_dir)
    linear_model = joblib.load(artifacts / "linear-baseline.joblib")
    val_frame = splits_to_linear_frame(splits["validation"])
    test_frame = splits_to_linear_frame(splits["test"])
    lin_val = train.predict_scores(linear_model, val_frame, include_dom=True)
    lin_test = train.predict_scores(linear_model, test_frame, include_dom=True)

    embedder = _make_embedder(args.embedder)
    backend: SlmBackend
    if args.mock_backend:
        backend = MockSlmBackend()
    else:  # pragma: no cover - requires GPU + optional slm extra
        backend = PeftSlmBackend(
            base_model_id=args.base_model,
            adapter_paths=_discover_adapter_paths(artifacts),
        )

    with EvidenceStore.open(args.store_dir, embedder=embedder) as store:
        report = run_comparison_ladder(
            splits,
            linear_scores_val=lin_val,
            linear_scores_test=lin_test,
            slm_backend=backend,
            store=store,
            output_dir=args.output,
            seed=args.seed,
            resamples=args.resamples,
            phishlang_csv=args.phishlang_csv,
            eval_batch_size=args.eval_batch_size,
            resume=args.resume,
        )
    print(json.dumps(report["pillars"], indent=2, sort_keys=True))


def _cmd_v4_serve(args: argparse.Namespace) -> None:  # pragma: no cover - long-running server entrypoint
    from phishme.service import DetectorRegistry, create_app, validate_loopback_host

    validate_loopback_host(args.host)
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("optional dependency 'uvicorn' is required; install phishme[serve]") from exc

    token, token_path = _resolve_bearer_token(args.token_file, Path(args.store_dir))
    embedder = _make_embedder(args.embedder)
    store = EvidenceStore.open(args.store_dir, embedder=embedder)
    adapter_paths = _discover_adapter_paths(args.artifacts_dir)
    backend: SlmBackend = (
        MockSlmBackend()
        if args.mock_backend
        else PeftSlmBackend(base_model_id=args.base_model, adapter_paths=adapter_paths)
    )
    calibrations, thresholds = _load_serving_calibration(args.calibration_file, args.artifacts_dir)

    registry = DetectorRegistry(
        store=store,
        slm_backend=backend,
        calibrations=calibrations,
        thresholds=thresholds,
    )
    app = create_app(
        registry,
        bearer_token=token,
        allowed_origins=tuple(args.allowed_origin),
    )
    print(
        json.dumps(
            {
                "host": args.host,
                "port": args.port,
                "loaded_adapters": sorted(adapter_paths),
                "calibrated_modes": sorted(calibrations),
                "token_source": str(token_path) if token_path else "PHISHME_V4_TOKEN",
            },
            indent=2,
            sort_keys=True,
        )
    )
    uvicorn.run(app, host=args.host, port=args.port)
