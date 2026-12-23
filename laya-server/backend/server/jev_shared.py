"""Laya late interaction: one state stream, isolated typed questions, no cross-question keys."""

import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from functools import partial
from itertools import batched
from types import MethodType

import torch
from torch.nn import functional

from .jev import QUESTION_BUDGET, question_cache_owner
from .jev_laya import GLYPHS, PHONETICS, adapter_settings


LAYOUT = "shared-v1"
LOCAL_BLOCK = 256
CPU_LOCAL_BLOCK = 64
BLOCK_THRESHOLD = 1024
CPU_HEAD_LIMIT = 32


def _cpu_linear(layer, input):
    if (not layer.training and torch.is_inference_mode_enabled() and input.ndim == 3
            and input.shape[1] > BLOCK_THRESHOLD and input.device.type == "cpu" and input.is_contiguous()
            and input.dtype == layer.weight.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
            and torch.backends.mkldnn.enabled and torch.backends.mkldnn.matmul.fp32_precision in ("none", "ieee")):
        try:
            return torch.ops.mkldnn._linear_pointwise.default(input, layer.weight, layer.bias, "none", [], None)
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError):
            del layer.forward
            logging.getLogger(__name__).warning("oneDNN linear unavailable; reverting to PyTorch linear")
    return functional.linear(input, layer.weight, layer.bias)


def _enable_cpu_linear(layers):
    if (torch.backends.cpu.get_cpu_capability() != "AVX512" or not torch.backends.mkldnn.is_available()
            or not hasattr(torch.backends.mkldnn, "matmul")
            or not hasattr(getattr(torch.ops.mkldnn, "_linear_pointwise", None), "default")):
        return
    for layer in layers.modules():
        if type(layer) is torch.nn.Linear and layer.weight.is_contiguous() and "forward" not in vars(layer):
            layer.forward = MethodType(_cpu_linear, layer)


def validate_adapter(settings):
    if not isinstance(settings, dict):
        raise ValueError("Incompatible Laya Jev adapter")
    expected = adapter_settings(settings.get("last_layers"))
    shared = {**expected, "layout": LAYOUT}
    visual = {**shared, "glyphs": GLYPHS}
    if settings not in (expected, shared, visual, {**visual, "phonetics": PHONETICS}):
        raise ValueError("Incompatible Laya Jev adapter")


def state_key(item):
    return tuple(item["input_ids"][-item["state_tokens"] - 1:]), item.get("glyphs")


class _StateKV:
    def __init__(self, identity):
        self.identity = identity
        self.layers = {}
        self.expires = 0.0

    def attend(self, layer, width, key, value, mask, window=None):
        if key.shape[2] == width:
            state_key, state_value = self.layers[layer]
            key = torch.cat((key, state_key), dim=2)
            value = torch.cat((value, state_value), dim=2)
        else:
            stop = width + window if window else None
            self.layers[layer] = tuple(tensor[:, :, width:stop].clone(memory_format=torch.contiguous_format)
                                       for tensor in (key, value))
        return key, value, mask[..., :key.shape[2]]


def _glyph_features(table, states, width):
    codes, offsets = [], []
    for tokens, spans in states:
        if spans is None or len(spans) != len(tokens) - 1:
            raise ValueError("Expected one glyph span per Laya state token")
        offsets.append(len(codes))
        for span in spans:
            offsets.append(len(codes))
            codes.extend(code for code in map(ord, span) if code < 65536)
        offsets.extend([len(codes)] * (width - len(tokens)))
    ids = torch.tensor(codes, dtype=torch.long).to(table.device, non_blocking=True)
    starts = torch.tensor(offsets).to(table.device, non_blocking=True)
    return functional.embedding_bag(ids, table, starts, mode="mean").view(len(states), width, -1)


def _padded(rows, fill, device, alignment=1):
    width = max(map(len, rows))
    width += -width % alignment
    values = torch.tensor([list(row) + [fill] * (width - len(row)) for row in rows])
    return values.to(device, non_blocking=True)


def _layers(encoder, hidden, layers, positions, masks):
    rotary = {kind: encoder.rotary_emb(hidden, positions, kind) for kind in masks}
    for layer in layers:
        kind = layer.attention_type
        hidden = layer(hidden, attention_mask=masks[kind], position_embeddings=rotary[kind])
    return hidden


def _masks(positions, visible, radius):
    offsets = positions.to(torch.int32)
    queries = offsets if visible.shape[1] == 1 else offsets[:, :visible.shape[1]]
    near = (queries[:, :, None] - offsets[:, None, :]).abs_() <= radius
    return {"full_attention": visible[:, None], "sliding_attention": (visible & near)[:, None]}


def laya_masks(attention_mask, radius, *, block=LOCAL_BLOCK):
    valid = attention_mask.bool()
    length = valid.shape[1]
    if length <= BLOCK_THRESHOLD:
        positions = torch.arange(length, device=valid.device)[None]
        return _masks(positions, valid[:, None], radius)
    full = None if valid.all() else valid[:, None, None, :]
    width = block + 2 * radius
    keys = functional.pad(valid, (radius, radius + (-length) % block)).unfold(1, width, block)
    positions = torch.arange(width, device=valid.device)
    window = (positions[:block, None] + radius - positions).abs() <= radius
    local = (keys[:, :, None, :] & window).reshape(-1, 1, block, width)
    return {"full_attention": full, "sliding_attention": local}


def laya_sdpa(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    batch, heads, length, depth = query.shape
    if isinstance(attention_mask, tuple):
        question_mask, state_mask, cache = attention_mask
        width = question_mask.shape[-2]
        if cache is not None:
            key, value, question_mask = cache.attend(module, width, key, value, question_mask,
                                                     kwargs.get("sliding_window"))
        questions, _ = sdpa_attention_forward(module, query[:, :, :width], key, value, question_mask, **kwargs)
        if length == width:
            return questions, None
        state, _ = laya_sdpa(module, query[:, :, width:], key[:, :, width:], value[:, :, width:], state_mask, **kwargs)
        return torch.cat((questions, state), dim=1), None
    if length <= BLOCK_THRESHOLD or not kwargs.get("sliding_window"):
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    radius = module.config.sliding_window
    if attention_mask is None or attention_mask.shape[-1] != attention_mask.shape[-2] + 2 * radius:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    block, width = attention_mask.shape[-2:]
    tail = (-length) % block
    count = (length + tail) // block

    def windows(states):
        padded = functional.pad(states, (0, 0, radius, radius + tail))
        blocks = padded.unfold(2, width, block)
        return blocks.permute(0, 2, 1, 4, 3).reshape(batch * count, heads, width, depth)

    queries = functional.pad(query, (0, 0, 0, tail)) if tail else query
    queries = queries.reshape(batch, heads, count, block, depth).transpose(1, 2)
    output, _ = sdpa_attention_forward(module, queries.reshape(batch * count, heads, block, depth),
                                       windows(key), windows(value), attention_mask, **kwargs)
    return output.reshape(batch, count * block, heads, depth)[:, :length].contiguous(), None


def use_laya_sdpa(encoder):
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    AttentionInterface.register("laya_sdpa", laya_sdpa)
    AttentionMaskInterface.register("laya_sdpa", sdpa_mask)
    encoder.set_attn_implementation("laya_sdpa")


def _decision_head(model, hidden, visible, query_width):
    separated = isinstance(visible, tuple)
    cache = None
    if separated:
        visible, state_mask, cache = visible
    for layer in model.head.layers:
        attention = layer.self_attn
        normalized = layer.norm1(hidden)
        packed = functional.linear(normalized, attention.in_proj_weight, attention.in_proj_bias)
        query, key, value = packed.unflatten(-1, (3, attention.num_heads, attention.head_dim)).permute(2, 0, 3, 1, 4)
        if cache is not None:
            key, value, visible = cache.attend(attention, query_width, key, value, visible)
        if layer is model.head.layers[-1]:
            hidden = hidden[:, :query_width]
            query = query[:, :, :query_width]
            visible = visible[:, :, :query_width]
        dropout = attention.dropout if attention.training else 0.0
        attended = functional.scaled_dot_product_attention(
            query[:, :, :visible.shape[2]], key, value, attn_mask=visible, dropout_p=dropout)
        if separated and query.shape[2] > query_width:
            context = functional.scaled_dot_product_attention(
                query[:, :, query_width:], key[:, :, query_width:], value[:, :, query_width:],
                attn_mask=state_mask, dropout_p=dropout)
            attended = torch.cat((attended, context), dim=2)
        hidden = hidden + layer.dropout1(attention.out_proj(attended.transpose(1, 2).flatten(-2)))
        intermediate = layer.dropout(layer.activation(layer.linear1(layer.norm2(hidden))))
        hidden = hidden + layer.dropout2(layer.linear2(intermediate))
    return hidden


class SharedLaya:
    def __init__(self, model, tokenizer, *, state_masks=None, serving=False):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.cpu_serving = serving and self.device.type == "cpu"
        self.reuse_state = self.cpu_serving and os.getenv("LAYA_CPU_REUSE_STATE") == "1"
        self._state_cache = None
        if self.cpu_serving:
            use_laya_sdpa(model.encoder)
            _enable_cpu_linear(model.encoder.layers)
        self.state_masks = partial(laya_masks, block=CPU_LOCAL_BLOCK) if self.cpu_serving else state_masks
        self.split = len(model.encoder.layers) - model.jev_settings["last_layers"]
        if self.split < 0 or any(param.requires_grad for layer in model.encoder.layers[:self.split]
                                 for param in layer.parameters()):
            raise ValueError("Expected a frozen Laya prefix")
        self.cache = OrderedDict()

    @property
    def _block_attention(self):
        return self.cpu_serving or (self.model.training and self.state_masks is not None)

    @torch.no_grad()
    def _prefix(self, rows):
        encoder = self.model.encoder
        ids = _padded(rows, self.tokenizer.pad_token_id, self.device, 1 if len(rows) == 1 else 8)
        positions = torch.arange(ids.shape[1], device=self.device)[None]
        valid = positions < torch.tensor(list(map(len, rows))).to(self.device, non_blocking=True)[:, None]
        radius = encoder.config.sliding_window
        masks = (self.state_masks(valid, radius) if self._block_attention
                 else _masks(positions, valid[:, None], radius))
        hidden = encoder.embeddings(input_ids=ids)
        return _layers(encoder, hidden, encoder.layers[:self.split], positions, masks), valid, masks

    @torch.no_grad()
    def _encode_heads(self, keys):
        hidden, _, _ = self._prefix([tokens for tokens, _, _ in keys])
        starts = _padded([[0, *markers] for _, markers, _ in keys], 0, self.device)
        stops = _padded([[*markers, len(tokens) - 1] for tokens, markers, _ in keys], 1, self.device)
        rows = torch.arange(len(keys), device=self.device)[:, None]
        sums = hidden.float().cumsum(1)
        spans = (sums[rows, stops - 1] - sums[rows, starts]) / (stops - starts - 1).clamp_min(1)[..., None]
        pooled = (hidden[rows, starts] + spans) * 0.5
        for key, vector in zip(keys, pooled.unbind(), strict=True):
            head = vector[:1 + len(key[1])]
            self.cache[key] = head.clone() if self.cpu_serving else head

    def _heads(self, keys):
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if not self.cpu_serving:
            if missing:
                size = max(1, QUESTION_BUDGET // max(len(key[0]) for key in missing))
                for batch in batched(missing, size):
                    self._encode_heads(batch)
            return torch.cat([self.cache[key] for key in keys])

        buckets = {}
        for key in missing:
            width = max(64, 1 << (len(key[0]) - 1).bit_length())
            buckets.setdefault(width, []).append(key)
        try:
            for width, group in buckets.items():
                for batch in batched(group, max(1, QUESTION_BUDGET // width)):
                    self._encode_heads(batch)
            for key in keys:
                self.cache.move_to_end(key)
            return torch.cat([self.cache[key] for key in keys])
        finally:
            while len(self.cache) > CPU_HEAD_LIMIT:
                self.cache.popitem(last=False)

    def _take_state_cache(self, states, owner):
        previous, self._state_cache = self._state_cache, None
        if (not self.reuse_state or self.model.training or type(owner) is not int or owner <= 0
                or len(states) != 1 or not torch.is_inference_mode_enabled()):
            return None
        state, = states
        if len(state[0]) - 1 <= BLOCK_THRESHOLD:
            return None
        encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()
        identity = owner, hashlib.sha256(encoded).digest()
        if previous is not None and previous.identity == identity and previous.expires > time.monotonic():
            return previous
        return _StateKV(identity)

    def _pack(self, items):
        states, keys, owners, offsets, types, readout, slots = {}, [], [], [], [], [], []
        owner = question_cache_owner.get() if self.cpu_serving else None
        offset = 0
        for number, item in enumerate(items, start=1):
            boundary = -item["state_tokens"] - 1
            tokens = item["input_ids"]
            state = state_key(item)
            if state not in states:
                states[state] = len(states)
                owners.append([])
                offsets.append([])
                types.append([])
                slots.append([])
            row = states[state]
            key = (tuple(tokens[:boundary]), tuple(item["markers"]), (item["qtype"], owner))
            length = 1 + len(key[1])
            start = len(owners[row])
            readout.append((row, range(start + 1, start + length)))
            owners[row].extend([number] * length)
            offsets[row].extend(range(-length, 0))
            types[row].extend([item["qtype"]] * length)
            slots[row].extend(range(offset, offset + length))
            offset += length
            keys.append(key)

        cache = self._take_state_cache(states, owner)
        prefix = _padded(owners, -1, self.device, 8)
        heads = self._heads(keys)[_padded(slots, 0, self.device, 8)]
        if cache is not None and cache.layers:
            context = heads[:, :0]
            valid = torch.ones((1, items[0]["state_tokens"] + 2), device=self.device, dtype=torch.bool)
            state_masks = {}
        else:
            context, valid, state_masks = self._prefix([[self.tokenizer.cls, *state] for state, _ in states])
            if self.tokenizer.glyphs is not None:
                features = _glyph_features(self.model.glyph_table, states, context.shape[1])
                context = context + self.model.glyph_projection(features)
        state_pos = torch.arange(valid.shape[1], device=self.device).expand(len(states), -1)
        positions = torch.cat((_padded(offsets, 0, self.device, 8), state_pos), dim=1)
        groups = torch.cat((prefix, valid.long() - 1), dim=1)
        separated = self._block_attention and valid.shape[1] > BLOCK_THRESHOLD
        queries = prefix if separated else groups
        visible = (groups[:, None] == 0) | ((groups[:, None] > 0) & (queries[:, :, None] == groups[:, None]))
        masks = _masks(positions, visible, self.model.encoder.config.sliding_window)
        if separated:
            masks = {kind: (mask, state_masks.get(kind), cache) for kind, mask in masks.items()}
            positions = positions[:, :heads.shape[1] + context.shape[1]]
        indices = _padded([slots for _, slots in readout], -1, self.device)
        rows = torch.tensor([row for row, _ in readout]).to(self.device, non_blocking=True)
        return heads, context, positions, masks, _padded(types, 0, self.device, 8), rows, indices, cache

    def score(self, items):
        model = self.model
        encoder = model.encoder
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported()):
            heads, context, positions, masks, types, rows, indices, cache = self._pack(items)
            hidden = _layers(encoder, torch.cat((heads, context), dim=1), encoder.layers[self.split:], positions, masks)
            hidden = encoder.final_norm(hidden)
            width = heads.shape[1]
            hidden = torch.cat((hidden[:, :width] + model.type_emb(types), hidden[:, width:]), dim=1)
            hidden = _decision_head(model, hidden, masks["full_attention"], width)
            logits = model.scorer(hidden[rows[:, None], indices.clamp_min(0)]).squeeze(-1).float()
        targets = _padded([item["target"] for item in items], 0.0, self.device) if "target" in items[0] else None
        logits = logits.masked_fill(indices < 0, -1e4)
        if cache is not None:
            cache.expires = time.monotonic() + 60
            self._state_cache = cache
        return logits, targets
