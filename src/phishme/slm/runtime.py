from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phishme.slm.prompts import (
    PROMPT_BUDGET_FILENAME,
    PROMPT_BUDGET_SCHEMA,
    VERDICT_JSON_PREFIX,
    PromptBudget,
)
from phishme.slm.supervision import SftExample, SftMode
from phishme.slm.verdict import SlmGeneration

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
TRAIN_PLAN_SCHEMA = "phishme-v4-qlora-plan-v2"
TRAINING_OBJECTIVE = "completion_only_weighted_verdict"


@dataclass(frozen=True)
class QloraTrainConfig:
    """Validated 4-bit QLoRA training configuration targeting local 8 GB VRAM (cloud-portable)."""

    output_dir: Path
    mode: SftMode = "rag"
    base_model_id: str = DEFAULT_BASE_MODEL
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    max_seq_length: int = 2048
    completion_token_reserve: int = 320
    verdict_loss_weight: float = 5.0
    epochs: int = 2
    learning_rate: float = 2e-4
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    seed: int = 42
    load_in_4bit: bool = True
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("closed_book", "rag"):
            raise ValueError(f"unsupported QLoRA mode: {self.mode!r}")
        if not self.base_model_id.strip():
            raise ValueError("base_model_id must be non-empty")
        for field_name, val in (
            ("lora_r", self.lora_r),
            ("lora_alpha", self.lora_alpha),
            ("max_seq_length", self.max_seq_length),
            ("completion_token_reserve", self.completion_token_reserve),
            ("epochs", self.epochs),
            ("per_device_batch_size", self.per_device_batch_size),
            ("gradient_accumulation_steps", self.gradient_accumulation_steps),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.completion_token_reserve >= self.max_seq_length:
            raise ValueError("completion_token_reserve must be smaller than max_seq_length")
        if (
            isinstance(self.verdict_loss_weight, bool)
            or not math.isfinite(self.verdict_loss_weight)
            or self.verdict_loss_weight < 1.0
        ):
            raise ValueError("verdict_loss_weight must be finite and >= 1.0")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.lora_dropout) or not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0, 1)")

    @property
    def max_prompt_tokens(self) -> int:
        """Prompt token budget shared by training and inference; the rest is reserved for the answer."""
        return self.max_seq_length - self.completion_token_reserve

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRAIN_PLAN_SCHEMA,
            "training_objective": TRAINING_OBJECTIVE,
            "base_model_id": self.base_model_id,
            "mode": self.mode,
            "output_dir": str(self.output_dir),
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "max_seq_length": self.max_seq_length,
            "completion_token_reserve": self.completion_token_reserve,
            "max_prompt_tokens": self.max_prompt_tokens,
            "verdict_loss_weight": self.verdict_loss_weight,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "per_device_batch_size": self.per_device_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "seed": self.seed,
            "load_in_4bit": self.load_in_4bit,
            "dry_run": self.dry_run,
        }


def train_lora_adapter(
    examples: Sequence[SftExample],
    config: QloraTrainConfig,
) -> dict[str, Any]:
    """Export verified SFT data and optionally run 4-bit QLoRA training with PEFT + TRL."""
    if not examples:
        raise ValueError("examples must not be empty")
    for ex in examples:
        if ex.mode != config.mode:
            raise ValueError(
                f"example {ex.sample_id!r} mode mismatch: expected {config.mode!r}, got {ex.mode!r}"
            )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "sft-train.jsonl"

    lines = [json.dumps(ex.to_dict(), ensure_ascii=False, sort_keys=True) for ex in examples]
    encoded = ("\n".join(lines) + "\n").encode("utf-8")
    jsonl_path.write_bytes(encoded)
    data_sha256 = hashlib.sha256(encoded).hexdigest()

    plan: dict[str, Any] = {
        **config.to_dict(),
        "example_count": len(examples),
        "phishing_count": sum(1 for ex in examples if ex.label == 1),
        "benign_count": sum(1 for ex in examples if ex.label == 0),
        "retrieval_dropped_count": sum(1 for ex in examples if ex.retrieval_dropped),
        "evidence_mode_counts": _count_by(ex.evidence_mode for ex in examples),
        "prompt_render_level_counts": _count_by(str(ex.prompt_render_level) for ex in examples),
        "prompt_budget_applied": all(ex.prompt_tokens is not None for ex in examples),
        "max_example_prompt_tokens": max((ex.prompt_tokens or 0) for ex in examples),
        "sft_jsonl_sha256": data_sha256,
        "peak_vram_gb": 0.0,
    }

    plan_path = out_dir / "train-plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if config.dry_run:
        return plan

    return _execute_qlora_training(examples, config, plan, out_dir, plan_path)


def current_peak_vram_gb() -> tuple[float, bool]:
    """Return (peak_vram_gb, measured) from CUDA when torch+CUDA is loaded and available."""
    import sys

    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return 0.0, False
    return float(torch_mod.cuda.max_memory_allocated()) / (1024**3), True


def _load_base_model_and_tokenizer(
    base_model_id: str,
    *,
    load_in_4bit: bool,
) -> tuple[Any, Any, Any]:  # pragma: no cover - requires GPU + optional slm extra
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "optional SLM dependencies are required; install phishme[slm]"
        ) from exc

    quant_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        if load_in_4bit
        else None
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {
        "quantization_config": quant_config,
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
    }
    import inspect

    if "use_kernels" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters or hasattr(
        AutoModelForCausalLM, "from_pretrained"
    ):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                use_kernels=False,
                **load_kwargs,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    return torch, model, tokenizer


@dataclass(frozen=True)
class EncodedSftExample:
    """Token IDs plus per-token loss weights for one chat example (prompt tokens carry zero weight)."""

    input_ids: tuple[int, ...]
    loss_weights: tuple[float, ...]
    prompt_tokens: int
    completion_tokens: int
    verdict_token_position: int

    def to_features(self) -> dict[str, Any]:
        return {
            "input_ids": list(self.input_ids),
            "loss_weights": list(self.loss_weights),
            "completion_tokens": self.completion_tokens,
        }


def encode_sft_example(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_seq_length: int,
    completion_token_reserve: int,
    verdict_loss_weight: float,
) -> EncodedSftExample:
    """Tokenize (system, user, assistant) for completion-only loss with an up-weighted verdict token.

    Raises ValueError instead of truncating: an example whose answer would not fit must never be trained,
    and the verdict token must sit exactly where inference reads the phishing/benign logits.
    """
    if len(messages) != 3 or messages[2].get("role") != "assistant":
        raise ValueError("SFT example must be (system, user, assistant) messages")
    prompt_text = tokenizer.apply_chat_template(list(messages[:2]), tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template output is not prefix-consistent; cannot isolate the completion")
    completion_text = full_text[len(prompt_text) :]

    prompt_ids = _encode(tokenizer, prompt_text)
    completion_ids = _encode(tokenizer, completion_text)
    if len(completion_ids) > completion_token_reserve:
        raise ValueError(
            f"completion needs {len(completion_ids)} tokens, above completion_token_reserve="
            f"{completion_token_reserve}"
        )
    max_prompt_tokens = max_seq_length - completion_token_reserve
    if len(prompt_ids) > max_prompt_tokens:
        raise ValueError(
            f"prompt needs {len(prompt_ids)} tokens, above the {max_prompt_tokens}-token budget; build the SFT "
            "data with build_sft_dataset(prompt_budget=...) using the same max_seq_length"
        )

    prefix_ids = _encode(tokenizer, VERDICT_JSON_PREFIX)
    if completion_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError(f"assistant completion must start with {VERDICT_JSON_PREFIX!r}")
    verdict_word = json.loads(str(messages[2]["content"]))["verdict"]
    verdict_ids = _encode(tokenizer, verdict_word)
    position = len(prefix_ids)
    if not verdict_ids or position >= len(completion_ids) or completion_ids[position] != verdict_ids[0]:
        raise ValueError("verdict token does not line up with the token scored at inference")
    # Inference tokenizes prompt + prefix as one string; it must produce exactly these IDs.
    if _encode(tokenizer, prompt_text + VERDICT_JSON_PREFIX) != prompt_ids + prefix_ids:
        raise ValueError("prompt/prefix tokenization differs between training and inference")

    weights = [0.0] * len(prompt_ids) + [1.0] * len(completion_ids)
    verdict_index = len(prompt_ids) + position
    weights[verdict_index] = float(verdict_loss_weight)
    return EncodedSftExample(
        input_ids=tuple(prompt_ids + completion_ids),
        loss_weights=tuple(weights),
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(completion_ids),
        verdict_token_position=verdict_index,
    )


def collate_left_padded(features: Sequence[Mapping[str, Any]], *, pad_token_id: int) -> dict[str, Any]:
    """Left-pad a batch so every completion ends at the right edge, then only score that tail.

    ``logits_to_keep`` covers the longest completion plus the last prompt position (which predicts the
    verdict prefix), so the model never materializes vocabulary logits for prompt tokens.
    """
    import torch

    if not features:
        raise ValueError("cannot collate an empty batch")
    max_len = max(len(f["input_ids"]) for f in features)
    batch = len(features)
    input_ids = torch.full((batch, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.long)
    loss_weights = torch.zeros((batch, max_len), dtype=torch.float32)
    for row, feature in enumerate(features):
        length = len(feature["input_ids"])
        input_ids[row, max_len - length :] = torch.tensor(feature["input_ids"], dtype=torch.long)
        attention_mask[row, max_len - length :] = 1
        loss_weights[row, max_len - length :] = torch.tensor(feature["loss_weights"], dtype=torch.float32)
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    keep = min(max_len, max(int(f["completion_tokens"]) for f in features) + 1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "loss_weights": loss_weights,
        "logits_to_keep": keep,
    }


def weighted_completion_loss(logits: Any, input_ids: Any, loss_weights: Any) -> Any:
    """Weighted next-token cross-entropy over the trailing ``logits.shape[1]`` positions.

    ``logits`` covers the last K positions; position t predicts token t+1, so the K-1 usable predictions
    are scored against the last K-1 tokens. Returns sum(w * ce) / sum(w) for the batch.
    """
    import torch
    import torch.nn.functional as F

    kept = int(logits.shape[1])
    if kept < 2:
        raise ValueError("need at least two kept positions to score a completion")
    predictions = logits[:, :-1, :].float()
    targets = input_ids[:, -(kept - 1) :]
    weights = loss_weights[:, -(kept - 1) :].to(predictions.dtype)
    token_loss = F.cross_entropy(
        predictions.reshape(-1, predictions.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).view_as(weights)
    total_weight = weights.sum()
    if float(total_weight) <= 0.0:
        return token_loss.sum() * 0.0
    return (token_loss * weights).sum() / torch.clamp(total_weight, min=1e-8)


def make_prompt_budget(tokenizer: Any, max_prompt_tokens: int) -> PromptBudget:
    """Prompt budget that counts tokens exactly as encode_sft_example and PeftSlmBackend tokenize."""

    def count_tokens(messages: Sequence[Mapping[str, str]]) -> int:
        text = tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        return len(_encode(tokenizer, text))

    return PromptBudget(max_prompt_tokens=int(max_prompt_tokens), count_tokens=count_tokens)


def load_tokenizer(base_model_id: str) -> Any:  # pragma: no cover - requires optional slm extra
    """Load only the base model tokenizer (no weights), e.g. to budget prompts before training."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("optional SLM dependencies are required; install phishme[slm]") from exc
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def write_prompt_budget(adapter_dir: Path, config: QloraTrainConfig) -> Path:
    """Persist the prompt budget next to the adapter so inference renders prompts the same way."""
    path = Path(adapter_dir) / PROMPT_BUDGET_FILENAME
    payload = {
        "schema": PROMPT_BUDGET_SCHEMA,
        "base_model_id": config.base_model_id,
        "max_seq_length": config.max_seq_length,
        "completion_token_reserve": config.completion_token_reserve,
        "max_prompt_tokens": config.max_prompt_tokens,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_prompt_budget_tokens(adapter_dir: Path | str) -> int | None:
    """Return the adapter's trained max_prompt_tokens, or None for adapters trained before budgets existed."""
    path = Path(adapter_dir) / PROMPT_BUDGET_FILENAME
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != PROMPT_BUDGET_SCHEMA:
        raise ValueError(f"unsupported prompt budget schema in {path}: {payload.get('schema')!r}")
    tokens = payload.get("max_prompt_tokens")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError(f"invalid max_prompt_tokens in {path}")
    return tokens


def _encode(tokenizer: Any, text: str) -> list[int]:
    return [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]


def _count_by(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _execute_qlora_training(
    examples: Sequence[SftExample],
    config: QloraTrainConfig,
    plan: dict[str, Any],
    out_dir: Path,
    plan_path: Path,
) -> dict[str, Any]:  # pragma: no cover - requires GPU + optional slm extra
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError(
            "optional SLM dependencies are required for QLoRA training; install phishme[slm,cloud]"
        ) from exc

    torch, model, tokenizer = _load_base_model_and_tokenizer(
        config.base_model_id,
        load_in_4bit=config.load_in_4bit,
    )
    # Encode (and validate) every example before spending any GPU time.
    encoded = [
        encode_sft_example(
            tokenizer,
            ex.messages,
            max_seq_length=config.max_seq_length,
            completion_token_reserve=config.completion_token_reserve,
            verdict_loss_weight=config.verdict_loss_weight,
        )
        for ex in examples
    ]
    plan["max_encoded_tokens"] = max(len(e.input_ids) for e in encoded)
    plan["max_completion_tokens"] = max(e.completion_tokens for e in encoded)
    plan["truncated_examples"] = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if config.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(config.target_modules),
        ),
    )

    class _WeightedCompletionTrainer(Trainer):
        loss_is_scaled_for_ga = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weights = inputs.pop("loss_weights")
            outputs = model(**inputs)
            loss = weighted_completion_loss(outputs.logits, inputs["input_ids"], weights)
            return (loss, outputs) if return_outputs else loss

    pad_id = int(tokenizer.pad_token_id)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        logging_steps=10,
        save_strategy="no",
        seed=config.seed,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit" if config.load_in_4bit else "adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = _WeightedCompletionTrainer(
        model=model,
        args=args,
        train_dataset=[e.to_features() for e in encoded],
        data_collator=lambda batch: collate_left_padded(batch, pad_token_id=pad_id),
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = out_dir / f"adapter-{config.mode.replace('_', '-')}"
    trained_model: Any = trainer.model
    assert trained_model is not None
    trained_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    write_prompt_budget(adapter_dir, config)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    plan["adapter_dir"] = str(adapter_dir)
    plan["peak_vram_gb"] = round(peak_vram_gb, 3)
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


class PeftSlmBackend:
    """Single-process 4-bit PyTorch/PEFT backend hot-swapping base, closed_book, and rag adapters."""

    def __init__(
        self,
        *,
        base_model_id: str = DEFAULT_BASE_MODEL,
        adapter_paths: Mapping[str, Path | str] | None = None,
        load_in_4bit: bool = True,
    ) -> None:  # pragma: no cover - requires GPU + optional slm extra
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError(
                "optional SLM dependencies are required for PeftSlmBackend; install phishme[slm]"
            ) from exc

        torch, base_model, tokenizer = _load_base_model_and_tokenizer(
            base_model_id,
            load_in_4bit=load_in_4bit,
        )
        self._torch = torch
        self.model_id = base_model_id
        self.active_adapter = "base"
        self._tokenizer = tokenizer
        self._registered_adapters: set[str] = set()
        loaded_model: Any = base_model
        self._prompt_budgets: dict[str, PromptBudget] = {}
        for idx, (name, path) in enumerate((adapter_paths or {}).items()):
            budget_tokens = read_prompt_budget_tokens(path)
            if budget_tokens is not None:
                self._prompt_budgets[name] = make_prompt_budget(tokenizer, budget_tokens)
            if idx == 0:
                loaded_model = PeftModel.from_pretrained(base_model, str(path), adapter_name=name)
            else:
                loaded_model.load_adapter(str(path), adapter_name=name)
            self._registered_adapters.add(name)
        loaded_model.eval()
        if hasattr(loaded_model, "generation_config") and loaded_model.generation_config is not None:
            loaded_model.generation_config.temperature = None
            loaded_model.generation_config.top_p = None
            loaded_model.generation_config.top_k = None
        self._model = loaded_model
        self._phish_token_id = self._first_token_id("phishing")
        self._benign_token_id = self._first_token_id("benign")

    def prompt_budget(self, adapter_name: str) -> PromptBudget | None:  # pragma: no cover
        """Prompt budget the adapter was trained with (None for 'base' and pre-budget adapters)."""
        return self._prompt_budgets.get(adapter_name)

    def _first_token_id(self, word: str) -> int:  # pragma: no cover
        ids = self._tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"tokenizer produced no token IDs for {word!r}")
        return int(ids[0])

    def set_adapter(self, adapter_name: str) -> None:  # pragma: no cover
        if adapter_name == "base":
            self.active_adapter = "base"
            return
        if adapter_name not in self._registered_adapters:
            raise ValueError(f"adapter {adapter_name!r} is not loaded")
        self._model.set_adapter(adapter_name)
        self.active_adapter = adapter_name

    def generate_verdict(
        self,
        messages: tuple[dict[str, str], dict[str, str]],
        *,
        adapter_name: str,
        max_new_tokens: int = 192,
    ) -> SlmGeneration:  # pragma: no cover
        self.set_adapter(adapter_name)
        t0 = time.perf_counter()

        prompt = self._tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
        prefixed_prompt = prompt + VERDICT_JSON_PREFIX
        inputs = self._tokenizer(prefixed_prompt, return_tensors="pt").to(self._model.device)
        adapter_ctx = (
            self._model.disable_adapter()
            if (adapter_name == "base" and self._registered_adapters)
            else contextlib.nullcontext()
        )

        with self._torch.no_grad(), adapter_ctx:
            if max_new_tokens <= 0:
                outputs = self._model(**inputs)
                next_logits = outputs.logits[0, -1, :]
                phishing_logit = float(next_logits[self._phish_token_id].item())
                benign_logit = float(next_logits[self._benign_token_id].item())
                raw_json = ""
            else:
                gen_out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                first_logits = gen_out.scores[0][0]
                phishing_logit = float(first_logits[self._phish_token_id].item())
                benign_logit = float(first_logits[self._benign_token_id].item())
                completion_ids = gen_out.sequences[0, inputs["input_ids"].shape[1] :]
                completion_text = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
                raw_json = VERDICT_JSON_PREFIX + completion_text

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SlmGeneration(
            phishing_logit=phishing_logit,
            benign_logit=benign_logit,
            raw_json_text=raw_json,
            adapter_name=adapter_name,
            latency_ms=latency_ms,
        )

    def generate_verdicts_batch(
        self,
        messages_list: Sequence[tuple[dict[str, str], dict[str, str]]],
        *,
        adapter_name: str,
        max_new_tokens: int = 192,
    ) -> list[SlmGeneration]:  # pragma: no cover
        """Left-padded greedy batched inference for faster offline evaluation."""
        if not messages_list:
            return []
        if len(messages_list) == 1:
            return [
                self.generate_verdict(
                    messages_list[0],
                    adapter_name=adapter_name,
                    max_new_tokens=max_new_tokens,
                )
            ]

        self.set_adapter(adapter_name)
        t0 = time.perf_counter()
        prompts = [
            self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
            + VERDICT_JSON_PREFIX
            for messages in messages_list
        ]

        orig_padding_side = self._tokenizer.padding_side
        self._tokenizer.padding_side = "left"
        try:
            inputs = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self._model.device)
        finally:
            self._tokenizer.padding_side = orig_padding_side

        adapter_ctx = (
            self._model.disable_adapter()
            if (adapter_name == "base" and self._registered_adapters)
            else contextlib.nullcontext()
        )
        results: list[SlmGeneration] = []
        with self._torch.no_grad(), adapter_ctx:
            if max_new_tokens <= 0:
                outputs = self._model(**inputs)
                last_logits = outputs.logits[:, -1, :]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = elapsed_ms / len(messages_list)
                for idx in range(len(messages_list)):
                    results.append(
                        SlmGeneration(
                            phishing_logit=float(last_logits[idx, self._phish_token_id].item()),
                            benign_logit=float(last_logits[idx, self._benign_token_id].item()),
                            raw_json_text="",
                            adapter_name=adapter_name,
                            latency_ms=per_item_ms,
                        )
                    )
                del outputs, last_logits
            else:
                gen_out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                first_scores = gen_out.scores[0]
                prompt_len = int(inputs["input_ids"].shape[1])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = elapsed_ms / len(messages_list)
                for idx in range(len(messages_list)):
                    completion_ids = gen_out.sequences[idx, prompt_len:]
                    completion_text = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
                    results.append(
                        SlmGeneration(
                            phishing_logit=float(first_scores[idx, self._phish_token_id].item()),
                            benign_logit=float(first_scores[idx, self._benign_token_id].item()),
                            raw_json_text=VERDICT_JSON_PREFIX + completion_text,
                            adapter_name=adapter_name,
                            latency_ms=per_item_ms,
                        )
                    )
                del gen_out, first_scores
        del inputs
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        return results
