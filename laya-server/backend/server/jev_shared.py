"""Laya late interaction: one state stream, isolated typed questions, no cross-question keys."""

import torch
from torch.nn import functional

from .jev_laya import GLYPHS, PHONETICS, adapter_settings


LAYOUT = "shared-v1"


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
    near = (queries[:, :, None] - offsets[:, None, :]).abs() <= radius
    return {"full_attention": visible[:, None], "sliding_attention": (visible & near)[:, None]}


def _decision_head(model, hidden, visible, query_width):
    separated = isinstance(visible, tuple)
    if separated:
        visible, state_mask = visible
    for layer in model.head.layers:
        attention = layer.self_attn
        normalized = layer.norm1(hidden)
        packed = functional.linear(normalized, attention.in_proj_weight, attention.in_proj_bias)
        query, key, value = packed.unflatten(-1, (3, attention.num_heads, attention.head_dim)).permute(2, 0, 3, 1, 4)
        if layer is model.head.layers[-1]:
            hidden = hidden[:, :query_width]
            query = query[:, :, :query_width]
            visible = visible[:, :, :query_width]
        dropout = attention.dropout if attention.training else 0.0
        attended = functional.scaled_dot_product_attention(
            query[:, :, :visible.shape[2]], key, value, attn_mask=visible, dropout_p=dropout)
        if separated and layer is not model.head.layers[-1]:
            context = functional.scaled_dot_product_attention(
                query[:, :, query_width:], key[:, :, query_width:], value[:, :, query_width:],
                attn_mask=state_mask, dropout_p=dropout)
            attended = torch.cat((attended, context), dim=2)
        hidden = hidden + layer.dropout1(attention.out_proj(attended.transpose(1, 2).flatten(-2)))
        intermediate = layer.dropout(layer.activation(layer.linear1(layer.norm2(hidden))))
        hidden = hidden + layer.dropout2(layer.linear2(intermediate))
    return hidden


class SharedLaya:
    def __init__(self, model, tokenizer, *, state_masks=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.state_masks = state_masks
        self.split = len(model.encoder.layers) - model.jev_settings["last_layers"]
        if self.split < 0 or any(param.requires_grad for layer in model.encoder.layers[:self.split]
                                 for param in layer.parameters()):
            raise ValueError("Expected a frozen Laya prefix")
        self.cache = {}

    @torch.no_grad()
    def _prefix(self, rows):
        encoder = self.model.encoder
        ids = _padded(rows, self.tokenizer.pad_token_id, self.device, 1 if len(rows) == 1 else 8)
        positions = torch.arange(ids.shape[1], device=self.device)[None]
        valid = positions < torch.tensor(list(map(len, rows))).to(self.device, non_blocking=True)[:, None]
        radius = encoder.config.sliding_window
        masks = (self.state_masks(valid, radius) if self.state_masks is not None and self.model.training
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
            self.cache[key] = vector[:1 + len(key[1])]

    def _pack(self, items):
        states, keys, owners, offsets, types, readout, slots = {}, [], [], [], [], [], []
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
            key = (tuple(tokens[:boundary]), tuple(item["markers"]), item["qtype"])
            length = 1 + len(key[1])
            start = len(owners[row])
            readout.append((row, range(start + 1, start + length)))
            owners[row].extend([number] * length)
            offsets[row].extend(range(-length, 0))
            types[row].extend([item["qtype"]] * length)
            slots[row].extend(range(offset, offset + length))
            offset += length
            keys.append(key)

        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            size = max(1, 8192 // max(len(key[0]) for key in missing))
            for start in range(0, len(missing), size):
                self._encode_heads(missing[start:start + size])
        prefix = _padded(owners, -1, self.device, 8)
        heads = torch.cat([self.cache[key] for key in keys])[_padded(slots, 0, self.device, 8)]
        context, valid, state_masks = self._prefix([[self.tokenizer.cls, *state] for state, _ in states])
        if self.tokenizer.glyphs is not None:
            features = _glyph_features(self.model.glyph_table, states, context.shape[1])
            context = context + self.model.glyph_projection(features)
        state_pos = torch.arange(context.shape[1], device=self.device).expand(len(states), -1)
        positions = torch.cat((_padded(offsets, 0, self.device, 8), state_pos), dim=1)
        groups = torch.cat((prefix, valid.long() - 1), dim=1)
        separated = self.model.training and self.state_masks is not None and context.shape[1] > 1024
        queries = prefix if separated else groups
        visible = (groups[:, None] == 0) | ((groups[:, None] > 0) & (queries[:, :, None] == groups[:, None]))
        masks = _masks(positions, visible, self.model.encoder.config.sliding_window)
        if separated:
            masks = {kind: (mask, state_masks[kind]) for kind, mask in masks.items()}
        indices = _padded([slots for _, slots in readout], -1, self.device)
        rows = torch.tensor([row for row, _ in readout]).to(self.device, non_blocking=True)
        return heads, context, positions, masks, _padded(types, 0, self.device, 8), rows, indices

    def score(self, items):
        model = self.model
        encoder = model.encoder
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported()):
            heads, context, positions, masks, types, rows, indices = self._pack(items)
            hidden = _layers(encoder, torch.cat((heads, context), dim=1), encoder.layers[self.split:], positions, masks)
            hidden = encoder.final_norm(hidden)
            width = heads.shape[1]
            hidden = torch.cat((hidden[:, :width] + model.type_emb(types), hidden[:, width:]), dim=1)
            hidden = _decision_head(model, hidden, masks["full_attention"], width)
            logits = model.scorer(hidden[rows[:, None], indices.clamp_min(0)]).squeeze(-1).float()
        targets = _padded([item["target"] for item in items], 0.0, self.device) if "target" in items[0] else None
        return logits.masked_fill(indices < 0, -1e4), targets
