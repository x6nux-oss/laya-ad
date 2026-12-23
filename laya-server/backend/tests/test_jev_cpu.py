import time
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModel, ModernBertConfig
from transformers.integrations import sdpa_attention

from server import jev, jev_laya, jev_shared


common = pytest.importorskip("laya.common")


@pytest.fixture
def tokenizer():
    return jev.LayaTokenizer(SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)),
                                            cls_token_id=1, sep_token_id=2, mask_token_id=3, pad_token_id=0))


@pytest.fixture
def engines(monkeypatch, tokenizer):
    monkeypatch.delenv("LAYA_CPU_REUSE_STATE", raising=False)
    monkeypatch.setattr(jev_laya, "load_tokenizer", Mock(return_value=tokenizer))
    config = ModernBertConfig(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                              num_attention_heads=2, pad_token_id=0, cls_token_id=1, sep_token_id=2,
                              bos_token_id=1, eos_token_id=2, mask_token_id=3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        encoder = AutoModel.from_config(config, attn_implementation="sdpa")
        model = common.DecisionModel(encoder, head_layers=2).requires_grad_(False).eval()
    model.jev_settings = {**jev_laya.adapter_settings(2), "layout": jev_shared.LAYOUT}
    dense = deepcopy(model)
    return jev_laya.LayaRuntime(model, None, "cpu"), dense


def _choice(instructions, label="ad"):
    return {"type": "choice", "instructions": instructions, "criteria": {"yes": label, "no": "clean"}}


def test_scan_passes_original_offsets_to_speaker_scope(tmp_path, monkeypatch):
    from functools import partial

    from server import jev_scan

    other = {"user": "2", "text": "旧" * 1100}
    state = {"message": {"text": "当前"}, "sender": {"user_id": 1}, "recent_context": [other]}
    request = jev.JevRequest(model=jev.MODEL_ID, state=state, questions={"flag": _choice("check")})
    text = jev._text(state)
    offsets = [(index, index + 1) for index in range(len(text))]
    raw = Mock(cls_token_id=1, sep_token_id=2, mask_token_id=3, pad_token_id=0,
               return_value={"input_ids": list(map(ord, text)), "offset_mapping": offsets})
    raw.encode.side_effect = lambda value, **kwargs: list(map(ord, value))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", Mock(return_value=raw))
    tokenizer = jev_laya.load_tokenizer(tmp_path, cache=False, glyphs=True)
    signature = jev_scan.question_digest(request.questions["flag"])
    tokenizer.evidence_scope = partial(jev_scan.speaker_scope, signature=signature)
    prompt = jev.compile_request(request, tokenizer)
    raw.assert_called_once_with(text, add_special_tokens=False, return_offsets_mapping=True)
    direct, options = prompt.evidence_scope
    assert options == [True, True] and len(direct) == len(prompt.state) and direct[-1]
    assert "".join(char for char, own in zip(text, direct) if not own) == jev._text(other)
    with pytest.raises(ValueError, match="cache"):
        jev_laya.load_tokenizer(tmp_path, cache=True)


@pytest.mark.parametrize("with_glyphs", [False, True])
def test_cpu_scores_full_8192_token_state_and_rejects_overflow(engines, monkeypatch, with_glyphs):
    runtime, _ = engines

    def encode_with_offsets(text, **kwargs):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    if with_glyphs:
        monkeypatch.setattr(runtime.tokenizer, "glyphs", encode_with_offsets)
    state = "".join(map(chr, range(0x4E00, 0x4E00 + 8192)))
    request = jev.JevRequest(model=jev.MODEL_ID, state=state, questions={"flag": _choice("check")})
    prompt = runtime.tokenizer.compile(request)
    score = Mock(return_value=(torch.zeros(1, 2), None))
    monkeypatch.setattr(runtime._cpu_shared, "score", score)
    result = jev.predict(request, runtime)
    assert result["usage"] == {"input_tokens": 8192 + prompt.question_tokens, "output_tokens": 0}
    item, = score.call_args.args[0]
    assert item["state_tokens"] == 8192
    assert item["input_ids"] == [*prompt.heads[0]["input_ids"], *map(ord, state), runtime.tokenizer.sep]
    assert item.get("glyphs") == (tuple(state) if with_glyphs else None)
    with pytest.raises(jev.TokenLimit, match="state"):
        jev.predict(request.model_copy(update={"state": request.state + "a"}), runtime)
    score.assert_called_once()


@torch.inference_mode()
def _check(engines, state, questions):
    runtime, dense = engines
    prompt = runtime.tokenizer.compile(jev.JevRequest(model=jev.MODEL_ID, state=state, questions=questions))
    items = [dict(prompt.item(index), state_tokens=prompt.state_tokens) for index in range(len(prompt.heads))]
    logits, _ = jev_shared.SharedLaya(dense, runtime.tokenizer).score(items)
    for actual, expected, count in zip(runtime.score(prompt), logits.softmax(-1), prompt.option_counts, strict=True):
        torch.testing.assert_close(torch.tensor(actual), expected[:count], atol=1e-6, rtol=1e-5)
    return prompt


def test_cpu_reuses_only_unchanged_questions(engines, monkeypatch):
    shared = engines[0]._cpu_shared
    encode = Mock(wraps=shared._encode_heads)
    monkeypatch.setattr(shared, "_encode_heads", encode)
    questions = {"flag": _choice("check"), "rank": {"type": "score", "instructions": "rank " * 10,
                                                   "criteria": ["low", "medium", "high"]}}
    _check(engines, "first", questions)
    assert [len(call.args[0]) for call in encode.call_args_list] == [1, 1]
    encode.reset_mock()
    _check(engines, "different state", questions)
    encode.assert_not_called()
    for changed in (_choice("review"), _choice("review", "promotion")):
        questions["flag"] = changed
        prompt = _check(engines, "different state", questions)
        encode.assert_called_once()
        assert [key[0] for key in encode.call_args.args[0]] == [tuple(prompt.heads[0]["input_ids"])]
        encode.reset_mock()


def test_cpu_question_cache_separates_api_keys_and_playground(engines):
    shared = engines[0]._cpu_shared
    for owner in (7, 9, None, 7):
        token = jev.question_cache_owner.set(owner)
        try:
            _check(engines, "sample", {"flag": _choice("check")})
        finally:
            jev.question_cache_owner.reset(token)
    assert len(shared.cache) == 3


def test_cpu_preserves_order_before_evicting_old_heads(engines):
    limit = jev_shared.CPU_HEAD_LIMIT
    questions = {str(index): _choice(str(index) + ("x" * 64 if index % 2 else "")) for index in range(limit + 2)}
    questions["repeat"] = questions["0"]
    prompt = _check(engines, "state", questions)
    assert [key[0] for key in engines[0]._cpu_shared.cache] == [
        tuple(head["input_ids"]) for head in prompt.heads[-limit:]]


@pytest.mark.parametrize("width,blocked", [(1024, False), (1025, True)])
def test_cpu_eval_sliding_blocks_match_dense(engines, monkeypatch, width, blocked):
    forward = sdpa_attention.sdpa_attention_forward
    blocks = []

    def trace(module, query, key, *args, **kwargs):
        if query.shape[-2] == jev_shared.CPU_LOCAL_BLOCK:
            blocks.append(key.shape[-2])
            assert not module.training and key.shape[-2] == jev_shared.CPU_LOCAL_BLOCK + 2 * module.config.sliding_window
        return forward(module, query, key, *args, **kwargs)

    monkeypatch.setattr(sdpa_attention, "sdpa_attention_forward", trace)
    state = ("abcdef" * width)[:width - 2]
    _check(engines, state, {"one": _choice("first"), "two": _choice("second")})
    assert bool(blocks) == blocked


def test_cpu_non_aligned_state_edits_match_dense(engines):
    state = ("abcdef" * 207)[:1237]
    questions = {"one": _choice("first"), "two": _choice("second")}
    for index in (0, len(state) // 2, len(state) - 3):
        _check(engines, state[:index] + "XYZ" + state[index + 3:], questions)


def test_cpu_padded_long_questions_match_dense(engines):
    _check(engines, "state", {"one": _choice("x" * 1031), "two": _choice("y" * 1189)})


@torch.inference_mode()
def test_cpu_linear_falls_back_once_for_unsupported_long_input(monkeypatch):
    layer = torch.nn.Linear(4, 8).eval()
    inputs = torch.ones(1, 1025, 4)
    expected = layer(inputs)
    kernel = Mock(side_effect=RuntimeError("unsupported"))
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512")
    monkeypatch.setattr(torch.backends, "mkldnn", SimpleNamespace(
        enabled=True, is_available=lambda: True, matmul=SimpleNamespace(fp32_precision="ieee")))
    monkeypatch.setattr(torch.ops.mkldnn, "_linear_pointwise", SimpleNamespace(default=kernel), raising=False)
    jev_shared._enable_cpu_linear(torch.nn.ModuleList([layer]))
    torch.testing.assert_close(layer(inputs[:, :1024]), expected[:, :1024])
    kernel.assert_not_called()
    for _ in range(2):
        torch.testing.assert_close(layer(inputs), expected)
    kernel.assert_called_once()


@pytest.fixture
def state_probe(engines, monkeypatch):
    shared = engines[0]._cpu_shared
    prefix = Mock(wraps=shared._prefix)
    monkeypatch.setattr(shared, "_prefix", prefix)

    def check(state, questions=None, *, owner=7):
        prefix.reset_mock()
        token = jev.question_cache_owner.set(owner)
        try:
            _check(engines, state, questions or {"flag": _choice("check")})
        finally:
            jev.question_cache_owner.reset(token)
        return sum(len(row) > 1024 for call in prefix.call_args_list for row in call.args[0])

    return shared, check


def test_cpu_state_reuse_is_opt_in_and_recomputes_answers(state_probe, monkeypatch):
    shared, check = state_probe
    state = "abc" * 343
    assert not shared.reuse_state and shared._state_cache is None
    assert check(state) == 1
    assert shared._state_cache is None
    shared.reuse_state = True
    assert check(state) == 1
    assert shared._state_cache.layers
    score = Mock(wraps=shared.model.scorer.forward)
    monkeypatch.setattr(shared.model.scorer, "forward", score)
    questions = {"flag": _choice("review"), "second": _choice("second"), "third": _choice("third")}
    assert check(state, questions) == 0
    questions["flag"] = _choice("review", "promotion")
    assert check(state, questions) == 0
    assert check(state, questions) == 0
    assert score.call_count == 3


def test_cpu_state_cache_requires_same_owner_content_and_fresh_entry(state_probe):
    shared, check = state_probe
    shared.reuse_state = True
    state = "a" * 1025
    changed = state[:512] + "b" + state[513:]
    assert check(state) == 1
    assert check(changed) == 1
    assert check(changed, owner=9) == 1
    assert 0 < shared._state_cache.expires - time.monotonic() <= 60
    shared._state_cache.expires = time.monotonic() - 1
    assert check(changed, owner=9) == 1
    for owner in (None, 0):
        assert check(changed, owner=owner) == 1
        assert shared._state_cache is None
    assert check(changed) == 1
    check(changed[:1024])
    assert shared._state_cache is None


def test_cpu_failed_score_discards_partial_state(state_probe, monkeypatch):
    shared, check = state_probe
    shared.reuse_state = True
    state = "a" * 1025
    with monkeypatch.context() as patch:
        patch.setattr(shared.model.scorer, "forward", Mock(side_effect=RuntimeError("scoring failed")))
        with pytest.raises(RuntimeError, match="scoring failed"):
            check(state)
    assert shared._state_cache is None
    assert check(state) == 1
    assert check(state) == 0


def test_cpu_same_token_ids_with_different_glyphs_miss_state_cache(state_probe, engines, monkeypatch):
    shared, check = state_probe
    shared.reuse_state = True

    def encode_as_unknown(text, **kwargs):
        return {"input_ids": [4] * len(text), "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    monkeypatch.setattr(shared.tokenizer, "glyphs", encode_as_unknown)
    for model in (shared.model, engines[1]):
        model.glyph_table = torch.zeros(128, model.encoder.config.hidden_size)
        model.glyph_table[ord("b"), 0] = 1
        model.glyph_projection = torch.nn.Identity()
    assert check("a" * 1025) == 1
    assert check("a" * 1024 + "b") == 1
    assert check("a" * 1024 + "b") == 0
