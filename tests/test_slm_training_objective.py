from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from phishme.dom_card import extract_dom_card
from phishme.rag.store import PrecedentMatch, RetrievalBundle
from phishme.slm.prompts import (
    PROMPT_RENDER_LEVELS,
    VERDICT_JSON_PREFIX,
    PromptBudget,
    build_messages,
    fit_messages,
    resolve_prompt_budget,
)
from phishme.slm.runtime import (
    QloraTrainConfig,
    encode_sft_example,
    make_prompt_budget,
    read_prompt_budget_tokens,
    write_prompt_budget,
)

_TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|\w+|[^\w\s]|\s+")


class _FakeChatTokenizer:
    """Word-level tokenizer with a Qwen-style chat template; deterministic IDs assigned on first sight."""

    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0}

    def apply_chat_template(self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool) -> str:
        assert tokenize is False
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = []
        for piece in _TOKEN_RE.findall(text):
            if piece not in self._vocab:
                self._vocab[piece] = len(self._vocab)
            ids.append(self._vocab[piece])
        return {"input_ids": ids}

    def token(self, token_id: int) -> str:
        return {v: k for k, v in self._vocab.items()}[token_id]


def _card(visible_words: int = 50):
    body = " ".join(f"word{i}" for i in range(visible_words))
    return extract_dom_card(
        "https://secure-paypa1-account.com/signin?next=home",
        "<html><head><title>PayPal Security Alert</title></head>"
        f"<body><h1>Confirm your PayPal account</h1><p>{body}</p>"
        "<form action='https://collect.net/p'><input type='password'></form></body></html>",
    )


def _evidence() -> RetrievalBundle:
    prec = PrecedentMatch(
        precedent_id="prec:aaaabbbbcccc",
        sample_id="aaaabbbbcccc0000",
        label=0,
        registrable_domain="docs.example",
        title="Docs",
        split="train",
        leakage_group="g1",
        rrf_score=0.03,
        dense_score=0.71,
        bm25_rank=1,
        summary="title=Docs; " + "x" * 250,
    )
    return RetrievalBundle(brand_matches=(), precedent_matches=(prec,))


def _messages(verdict: str = "phishing") -> tuple[dict[str, str], ...]:
    sys_msg, user_msg = build_messages(_card(), _evidence())
    answer = json.dumps(
        {"verdict": verdict, "rationale": "Short reason.", "evidence_citations": [], "dom_signals": []},
        separators=(", ", ": "),
    )
    return (sys_msg, user_msg, {"role": "assistant", "content": answer})


def test_encode_sft_example_masks_prompt_and_upweights_the_scored_verdict_token():
    tok = _FakeChatTokenizer()
    enc = encode_sft_example(
        tok, _messages("phishing"), max_seq_length=4096, completion_token_reserve=320, verdict_loss_weight=5.0
    )

    assert len(enc.input_ids) == len(enc.loss_weights) == enc.prompt_tokens + enc.completion_tokens
    assert all(w == 0.0 for w in enc.loss_weights[: enc.prompt_tokens])
    completion_weights = enc.loss_weights[enc.prompt_tokens :]
    assert sorted(set(completion_weights)) == [1.0, 5.0]
    assert completion_weights.count(5.0) == 1
    # The up-weighted token is the verdict word, right after the prefix the inference path appends.
    assert tok.token(enc.input_ids[enc.verdict_token_position]) == "phishing"
    prefix_len = len(tok(VERDICT_JSON_PREFIX)["input_ids"])
    assert enc.verdict_token_position == enc.prompt_tokens + prefix_len
    # The completion ends with the chat end marker, so the model learns to stop.
    assert tok.token(enc.input_ids[-2]) == "<|im_end|>"


def test_encode_sft_example_refuses_to_truncate_instead_of_dropping_the_answer():
    tok = _FakeChatTokenizer()
    messages = _messages()
    prompt_len = len(tok(tok.apply_chat_template(list(messages[:2]), tokenize=False, add_generation_prompt=True))["input_ids"])

    with pytest.raises(ValueError, match="prompt needs"):
        encode_sft_example(
            tok, messages, max_seq_length=prompt_len + 100, completion_token_reserve=120, verdict_loss_weight=5.0
        )
    with pytest.raises(ValueError, match="completion needs"):
        encode_sft_example(tok, messages, max_seq_length=4096, completion_token_reserve=3, verdict_loss_weight=5.0)

    bad = (*messages[:2], {"role": "assistant", "content": '{"rationale": "x", "verdict": "benign"}'})
    with pytest.raises(ValueError, match="must start with"):
        encode_sft_example(tok, bad, max_seq_length=4096, completion_token_reserve=320, verdict_loss_weight=5.0)


def test_left_padded_collation_and_weighted_loss_ignore_prompt_tokens():
    torch = pytest.importorskip("torch")
    from phishme.slm.runtime import collate_left_padded, weighted_completion_loss

    features = [
        {"input_ids": [5, 6, 7, 8, 9], "loss_weights": [0.0, 0.0, 0.0, 5.0, 1.0], "completion_tokens": 2},
        {"input_ids": [3, 4, 2], "loss_weights": [0.0, 1.0, 1.0], "completion_tokens": 2},
    ]
    batch = collate_left_padded(features, pad_token_id=0)
    assert batch["input_ids"].tolist() == [[5, 6, 7, 8, 9], [0, 0, 3, 4, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 4], [0, 0, 0, 1, 2]]
    assert batch["logits_to_keep"] == 3

    torch.manual_seed(0)
    vocab = 12
    logits = torch.randn(2, batch["logits_to_keep"], vocab)
    loss = weighted_completion_loss(logits, batch["input_ids"], batch["loss_weights"])

    # Manual: kept positions predict the last two tokens of each row.
    ce = torch.nn.functional.cross_entropy
    targets = batch["input_ids"][:, -2:]
    weights = batch["loss_weights"][:, -2:]
    per_token = ce(logits[:, :-1, :].reshape(-1, vocab), targets.reshape(-1), reduction="none").view(2, 2)
    expected = (per_token * weights).sum() / weights.sum()
    assert torch.allclose(loss, expected)

    # Boosting the correct class where the weight is 1 lowers the loss; where the weight is 0 it does nothing.
    weighted_pos = logits.clone()
    weighted_pos[1, 0, 4] += 20.0  # row 1 position predicting token 4 (weight 1)
    assert weighted_completion_loss(weighted_pos, batch["input_ids"], batch["loss_weights"]) < loss
    masked = batch["loss_weights"].clone()
    masked[1, -2] = 0.0  # treat row 1's first scored token as a prompt token
    assert torch.allclose(
        weighted_completion_loss(weighted_pos, batch["input_ids"], masked),
        weighted_completion_loss(logits, batch["input_ids"], masked),
    )


def test_fit_messages_shrinks_only_free_text_until_the_budget_fits():
    card = _card(visible_words=200)
    evidence = _evidence()

    def count(messages: Any) -> int:
        return sum(len(m["content"]) for m in messages) // 4

    full = fit_messages(card, evidence, budget=None)
    assert full.render_level == 0 and full.prompt_tokens is None
    full_tokens = count(full.messages)

    fitted = fit_messages(card, evidence, budget=PromptBudget(max_prompt_tokens=full_tokens - 150, count_tokens=count))
    assert fitted.within_budget is True
    assert 0 < fitted.render_level < len(PROMPT_RENDER_LEVELS)
    assert fitted.prompt_tokens is not None and fitted.prompt_tokens <= full_tokens - 150
    user = fitted.messages[1]["content"]
    for kept in ("structural_flags: is_https=1", "page_profile: url_length=", "prec:aaaabbbbcccc", "label=benign"):
        assert kept in user

    impossible = fit_messages(card, evidence, budget=PromptBudget(max_prompt_tokens=5, count_tokens=count))
    assert impossible.within_budget is False
    assert impossible.render_level == len(PROMPT_RENDER_LEVELS) - 1
    assert "visible_text: none" in impossible.messages[1]["content"]


def test_prompt_budget_round_trips_with_the_adapter_and_resolves_per_adapter(tmp_path: Path):
    cfg = QloraTrainConfig(output_dir=tmp_path, mode="rag", max_seq_length=2048, completion_token_reserve=320)
    assert cfg.max_prompt_tokens == 1728
    assert cfg.to_dict()["training_objective"] == "completion_only_weighted_verdict"
    assert read_prompt_budget_tokens(tmp_path) is None
    write_prompt_budget(tmp_path, cfg)
    assert read_prompt_budget_tokens(tmp_path) == 1728

    tok = _FakeChatTokenizer()
    budget = make_prompt_budget(tok, 1728)
    messages = build_messages(_card(), _evidence())
    expected = len(tok(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))["input_ids"])
    assert budget.count_tokens(messages) == expected

    class _Backend:
        def prompt_budget(self, adapter_name: str) -> PromptBudget | None:
            return budget if adapter_name == "rag" else None

    assert resolve_prompt_budget(_Backend(), "rag") is budget
    assert resolve_prompt_budget(_Backend(), "base") is None
    assert resolve_prompt_budget(object(), "rag") is None

    with pytest.raises(ValueError, match="completion_token_reserve"):
        QloraTrainConfig(output_dir=tmp_path, max_seq_length=256, completion_token_reserve=256)
    with pytest.raises(ValueError, match="verdict_loss_weight"):
        QloraTrainConfig(output_dir=tmp_path, verdict_loss_weight=0.5)
