"""Full-state Jev encoder for Scan checkpoints and releases."""

import hashlib
import json
import threading
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as functional

from .jev import MODEL_ID, V32_MODEL_ID, _text, compile_request
from .jev_laya import BASE_FILES, load_tokenizer


ARCHITECTURE = "laya-scan-3"
EXTENDED = "laya-scan-4"
WIDE = "laya-scan-5"
EVIDENCE = "laya-scan-6"
RELEASE_METADATA = {
    "architecture": EVIDENCE, "objective": "margin-v1", "background": "context-v1",
    "recall": "recall-v1", "history": "speaker-v1",
    "message_question": "d10c1fcdc0394187895cc82e9bf0eba8c8b5d1971947d2617bc29a10b06e1311",
}
ROLE_METADATA = {**RELEASE_METADATA, 'roles': 'scope-v1'}
TECH_METADATA = {**ROLE_METADATA, 'contacts': 'sticker-links-v2'}
SHORT_LIMIT = 384
WIDE_WORD = 256
WIDE_SHAPE = 128
WORD = 128
SHAPE = 64
WIDTH = 96
HEADS = 4


def question_digest(question):
    return hashlib.sha256(json.dumps(question.model_dump(), sort_keys=True).encode()).hexdigest()


def speaker_scope(request, offsets, counts, *, signature, roles=None):
    state = request.state
    if len(offsets) <= 1024 or not isinstance(state, dict) or state.get('review_history'):
        return None
    entries, sender = state.get('recent_context'), state.get('sender')
    if not (isinstance(entries, list) and entries and isinstance(sender, dict) and isinstance(state.get('message'), dict)):
        return None

    def identity(value):
        text = str(value).strip()
        digits = text.removeprefix('-')
        if not digits.isascii() or not digits.isdecimal() or len(digits) > 20:
            return None
        return int(text) or None

    if roles is not None:
        from .jev_roles import AD_REFERENCE, OTHER, _history_role, _identity

        author = _identity(sender)
        if not any(author):
            return None
    else:
        author = identity(sender.get('user_id'))
        if author is None:
            return None
    options = []
    for question, count in zip(request.questions.values(), counts, strict=True):
        match = question.type == 'choice' and count == 2 and question_digest(question) == signature
        options.extend([match] * count)
    if not any(options):
        return None
    keys = list(state)
    prefix = {key: state[key] for key in keys[:keys.index('recent_context')]}
    cursor = len(_text(prefix)) - 1 + bool(prefix) + len('"recent_context":[')
    other = bytearray(cursor)
    for entry in entries:
        if roles is not None:
            different = _history_role(author, entry) == OTHER
        else:
            user = identity(entry.get('user')) if isinstance(entry, dict) else None
            different = user is not None and user != author
        size = len(_text([entry])) - 2
        other.extend(bytes([different]) * size)
        other.append(0)
    direct = [not any(other[start:stop]) for start, stop in offsets]
    references = sum(role >= AD_REFERENCE for role in roles) if roles is not None else 0
    if len(offsets) - references <= 1024 or (sum(direct) - references) * 2 >= len(offsets) - references:
        return None
    return [*direct, True], options


def pack_questions(heads, device, *, routes=False):
    tokens, offsets, instructions, options = [], [], [], []
    for head in heads:
        ids, markers = head["input_ids"], head["markers"]
        header = len(offsets)
        offsets.append(len(tokens))
        tokens.extend(ids[:markers[0]])
        tokens.append(ids[-1])
        for start, stop in zip(markers, [*markers[1:], len(ids) - 1], strict=True):
            instructions.append(header)
            options.append(len(offsets))
            offsets.append(len(tokens))
            tokens.extend(ids[start:stop])
    positions = [(2 * index + 1 - size) / (size * size)
                 for start, stop in zip(offsets, [*offsets[1:], len(tokens)], strict=True)
                 for size in (stop - start,) for index in range(size)]
    packed = tuple(torch.tensor(values, device=device)
                   for values in (tokens, offsets, instructions, options, positions))
    if routes:
        from laya.common import QTYPES

        routing = []
        for head in heads:
            choice = head['qtype'] == QTYPES['choice']
            first = len(routing)
            for index in range(len(head['markers'])):
                partner = first + 1 - index if choice and len(head['markers']) == 2 else first + index
                routing.append((int(choice), int(head['qtype'] == QTYPES['score']), partner))
        packed += (torch.tensor(routing, device=device),)
    return packed


def span_vectors(table, codes, widths):
    offsets = widths.cumsum(0) - widths
    return functional.embedding_bag(codes.long(), table, offsets, mode="mean")


def glyph_vectors(table, spans):
    codes, widths = [], []
    for span in spans:
        start = len(codes)
        codes.extend(ord(char) for char in span if ord(char) < 65536)
        widths.append(len(codes) - start)
    widths.append(0)
    return span_vectors(table, torch.tensor(codes, dtype=torch.long, device=table.device),
                        torch.tensor(widths, dtype=torch.long, device=table.device))


class LocalBlock(nn.Module):
    def __init__(self, distance, width=WIDTH):
        super().__init__()
        self.distance = distance
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, state, valid):
        distance = self.distance
        current = self.norm(state)
        if valid is not None:
            current = current * valid.unsqueeze(-1)
        elif state.device.type == 'cpu' and state.size(1) > 1024 and torch.is_inference_mode_enabled():
            neighbors = current.new_empty((*current.shape[:2], current.size(-1) * 3))
            left, center, right = neighbors.chunk(3, -1)
            left[:, :distance] = 0
            left[:, distance:] = current[:, :-distance]
            center.copy_(current)
            right[:, -distance:] = 0
            right[:, :-distance] = current[:, distance:]
            return self.mix(neighbors).add_(state)
        padded = functional.pad(current, (0, 0, distance, distance))
        neighbors = torch.cat((padded[:, :-2 * distance], current, padded[:, 2 * distance:]), dim=-1)
        return state + self.mix(neighbors)


class GlobalExchange(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.route = nn.Linear(width, 32, bias=False)
        self.project = nn.Linear(width, width, bias=False)

    def forward(self, state, valid):
        content = self.norm(state)
        read, write = self.route(content).chunk(2, -1)
        if valid is not None:
            read = read.masked_fill(~valid.unsqueeze(-1), -torch.inf)
        slots = read.transpose(1, 2).softmax(-1) @ content
        return state + write.softmax(-1) @ self.project(slots)


class LocalEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64))
        self.word = nn.Linear(WIDE_WORD, 32)
        self.visual = nn.Linear(WIDE_SHAPE // 2, 16)
        self.sound = nn.Linear(WIDE_SHAPE // 2, 16)
        self.blocks = nn.ModuleList(LocalBlock(distance, 128) for distance in (1, 2, 4, 8))
        self.detect = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 1))
        self.threat = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.threat[-1].weight)
        nn.init.zeros_(self.threat[-1].bias)
        self.register_buffer('anchors', torch.zeros(6, 256))
        self.register_buffer('mix', torch.zeros(2))
        self.margin = None
        self.background = None
        self.recall = None
        self.speaker = None

    def enable_margin(self):
        if self.margin is not None:
            raise ValueError('Short-message margin already enabled')
        self.margin = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.margin[-1].weight)
        nn.init.constant_(self.margin[-1].bias, -5)
        self.margin.to(self.anchors.device)

    def margin_boost(self, features):
        return 4 * self.margin(features).squeeze(-1).float().sigmoid()

    def enable_background(self):
        if self.margin is None or self.background is not None:
            raise ValueError('Expected a margin checkpoint without background correction')
        self.background = nn.Sequential(nn.Linear(136 + 256, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.background[-1].weight)
        nn.init.zeros_(self.background[-1].bias)
        self.background.to(self.anchors.device)

    def enable_recall(self):
        if self.background is None or self.recall is not None:
            raise ValueError('Expected a background checkpoint without recall correction')
        self.recall = nn.Sequential(nn.Linear(128 + 256 + 256, 128), nn.GELU(), nn.Dropout(0.15),
                                    nn.Linear(128, 1)).to(self.anchors.device)

    def enable_speaker(self):
        if self.recall is None or self.speaker is not None:
            raise ValueError('Expected a recall checkpoint without speaker attribution')
        self.speaker = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64), nn.GELU(), nn.Dropout(0.15),
                                     nn.Linear(64, 1)).to(self.anchors.device)
        nn.init.zeros_(self.speaker[-1].weight)
        nn.init.constant_(self.speaker[-1].bias, -5)

    def correct_background(self, ids, valid, hidden, scores, context, protection):
        ids = ids.long()
        mask = torch.ones_like(scores) if valid is None else valid.float()
        counts = scores.new_zeros((len(ids), 256000)).scatter_add_(1, ids, mask)
        frequency = counts.gather(1, ids).log1p()
        stats = torch.stack((scores * mask, frequency * mask), 1)
        windows = [functional.avg_pool1d(stats, size, 1, size // 2) for size in (5, 13, 41)]
        features = torch.cat((hidden, torch.cat([stats, *windows], 1).transpose(1, 2), context), -1)
        delta = self.background(features).squeeze(-1).float()
        delta = delta + protection * (-delta).relu()
        weight = ((mask.sum(1, keepdim=True) - 1024) / 1024).clamp(0, 1)
        return scores + weight * delta

    def tokens(self, state, words, glyphs, valid, ids, context=None, protection=None):
        visual, sound = glyphs.chunk(2, -1)
        local = torch.cat((self.semantic(state), self.word(words), self.visual(visual), self.sound(sound)), -1)
        for block in self.blocks:
            local = block(local, valid)
        hidden = self.detect[0](local)
        scores = self.detect[1](hidden).squeeze(-1).float()
        recall = None
        if self.recall is not None:
            early = functional.layer_norm(state, (256,))
            recall = self.recall(torch.cat((hidden, early, context), -1)).squeeze(-1).float()
        if self.background is not None and scores.size(1) > 1024:
            corrected = self.correct_background(ids, valid, hidden, scores, context, protection)
            if recall is not None:
                recall = recall + (corrected - scores)
            scores = corrected
        if valid is not None:
            scores = scores.masked_fill(~valid, -torch.inf)
            if recall is not None:
                recall = recall.masked_fill(~valid, -torch.inf)
        return scores, recall

    def affinities(self, questions, routes):
        distance = (questions[:, None].float() - self.anchors).square().mean(-1)
        affinity = (1 - 16 * distance).clamp_min(0)
        direction = (affinity[:, 0] - affinity[:, 1]) * routes[:, 0]
        rating = affinity[:, 2:].amax(-1) * routes[:, 1]
        return direction, rating

    def forward(self, logits, features, questions, routes, scores, valid, recall=None, scope=None):
        direction, rating = self.affinities(questions, routes)
        length = scores.new_full((len(scores), 1), scores.size(1)) if valid is None else valid.sum(1, keepdim=True)
        long = ((length - SHORT_LIMIT) / (1024 - SHORT_LIMIT)).clamp(0, 1)
        peak = scores.amax(1, keepdim=True)
        if scope is not None:
            direct, options, pooled = scope
            peak = torch.where(options, scores.masked_fill(~direct, -torch.inf).amax(1, keepdim=True), peak)
        boost = (1 - long) * self.mix[0] * (peak - 3).relu()
        blend = long * self.mix[1]
        change = (boost + blend * peak) * direction * 0.5 - blend * direction.abs() * logits
        if self.margin is not None:
            change = change + (1 - long) * direction * self.margin_boost(features)
        result = logits + change + rating * self.threat(features.detach()).squeeze(-1)
        if recall is not None:
            partner = routes[:, 2]
            sign = direction.sign()
            matched = (direction.abs() > 0.95) & (sign * direction[partner] < -0.95)
            margin = sign * (result - result[:, partner])
            support = recall.amax(1, keepdim=True)
            if scope is not None:
                owned = recall.masked_fill(~direct, -torch.inf).amax(1, keepdim=True)
                support = torch.where(options, owned.maximum(self.speaker(pooled).float()), support)
            extra = (support - margin).relu()
            result = result + 0.5 * matched * sign * extra
        return result


class LayaScan(nn.Module):
    def __init__(self, words, shapes, boundaries, *, wide=False):
        super().__init__()
        self.register_buffer("words", words)
        self.register_buffer("shapes", shapes)
        self.register_buffer("boundaries", boundaries)
        width, self.heads = (256, 8) if wide else (WIDTH, HEADS)
        word = words.size(1)
        self.input = nn.Sequential(nn.Dropout(0.1), nn.Linear(word + shapes.size(1), width))
        self.structure = nn.Linear(word + 2, width, bias=False)
        distances = (1, 2, 4, 8, 16, 32, 64, 1, 2, 4) if wide else (1, 2, 4, 8)
        self.blocks = nn.ModuleList(LocalBlock(distance, width) for distance in distances)
        self.exchange = GlobalExchange(width) if wide else None
        self.norm = nn.LayerNorm(width)
        self.question = nn.Sequential(nn.LayerNorm(word * 2), nn.Linear(word * 2, width), nn.GELU())
        self.combine = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width),
                                     nn.LayerNorm(width))
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, width * 2)
        self.pool = nn.Sequential(nn.Linear(width * 2, width), nn.LayerNorm(width))
        self.output = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1))
        self.evidence = None
        self.roles = None

    def enable_evidence(self):
        if self.exchange is None or self.evidence is not None:
            raise ValueError('Expected a Wide parent without evidence heads')
        self.requires_grad_(False).eval()
        self.evidence = LocalEvidence().to(self.words.device)

    def extend_context(self):
        if len(self.blocks) != 4:
            raise ValueError('Expected the four-block scan encoder')
        for distance in (16, 32, 64):
            block = LocalBlock(distance).to(self.words.device)
            nn.init.zeros_(block.mix[-1].weight)
            nn.init.zeros_(block.mix[-1].bias)
            self.blocks.append(block)

    def questions(self, packed):
        tokens, offsets, instructions, options, positions = packed[:5]
        mean = functional.embedding_bag(tokens, self.words, offsets, mode="mean")
        order = functional.embedding_bag(tokens, self.words, offsets, mode="sum", per_sample_weights=positions)
        summaries = self.question(torch.cat((mean, order), dim=-1))
        first, second = summaries[instructions], summaries[options]
        return self.combine(torch.cat((first, second, first * second), dim=-1))

    def layout(self, ids, words, valid):
        position = torch.arange(1, ids.size(1) + 1, device=ids.device).expand_as(ids)
        markers = self.boundaries[ids]
        if valid is not None:
            markers = markers.masked_fill(~valid, 0)
        selected = markers.eq(markers.amax(1, keepdim=True)) & markers.ne(0)
        marker = torch.where(selected, position, 0).cummax(1).values
        keys = functional.avg_pool1d(functional.pad(words.transpose(1, 2), (7, 0)), 8, stride=1).transpose(1, 2)
        field = functional.pad(keys, (0, 0, 1, 0)).gather(1, marker.unsqueeze(-1).expand_as(words))
        length = ids.size(1) if valid is None else valid.sum(1, keepdim=True)
        distance = torch.stack((position / length, (position - marker).log1p() / 9), dim=-1)
        return self.structure(torch.cat((field, distance), dim=-1))

    def encode_local(self, ids, glyphs, valid):
        words = functional.embedding(ids, self.words)
        state = self.input(torch.cat((words, glyphs), dim=-1)) + self.layout(ids, words, valid)
        for block in self.blocks[:4]:
            state = block(state, valid)
        return state, words

    def forward(self, ids, glyphs, questions, valid=None, routes=None, *, features_only=False, return_features=False,
                return_evidence=False, scope=None):
        state, words = self.encode_local(ids, glyphs, valid)
        local = state
        background = (self.evidence is not None and self.evidence.background is not None
                      and not features_only and ids.size(1) > 1024)
        if background:
            questions = torch.cat((questions, self.evidence.anchors[2:]))
        for index, block in enumerate(self.blocks[4:], 4):
            state = block(state, valid)
            if index == 4 and self.exchange is not None:
                state = self.exchange(state, valid)
        state = self.norm(state)
        peak = state if valid is None else state.masked_fill(~valid.unsqueeze(-1), -torch.inf)
        peak = peak.amax(dim=1, keepdim=True)
        heads = (self.heads, state.size(-1) // self.heads)
        key, value = self.key_value(state).unflatten(-1, (2, *heads)).unbind(-3)
        query = self.query(questions).unflatten(-1, heads).transpose(0, 1)
        context = functional.scaled_dot_product_attention(
            query.unsqueeze(0).expand(len(ids), -1, -1, -1), key.transpose(1, 2), value.transpose(1, 2),
            attn_mask=None if valid is None else valid[:, None, None, :],
        ).transpose(1, 2).flatten(-2)
        document = self.pool(torch.cat((context, peak.expand_as(context)), dim=-1))
        query = questions.unsqueeze(0).expand_as(document)
        features = torch.cat((document, query, document * query, context), dim=-1)
        logits = self.output(features).squeeze(-1)
        if features_only:
            return logits, features
        if self.evidence is not None:
            if routes is None:
                raise ValueError('Evidence heads require question types')
            protection = None
            if background:
                severity = logits[:, -4:] + self.evidence.threat(features[:, -4:]).squeeze(-1)
                protection = severity.float().softmax(-1)[:, 2:].sum(-1, keepdim=True)
                logits, features, questions = logits[:, :-4], features[:, :-4], questions[:-4]
            scores, recall = self.evidence.tokens(local, words, glyphs, valid, ids, state, protection)
            if scope is not None:
                direct, options = scope
                if len(ids) == 1 and ids.device.type == 'cpu':
                    early = functional.layer_norm(local[direct], (256,)).amax(0)
                    pooled = torch.cat((early, state[direct].amax(0))).unsqueeze(0)
                else:
                    signals = torch.cat((functional.layer_norm(local, (256,)), state), dim=-1)
                    pooled = signals.masked_fill(~direct.unsqueeze(-1), -torch.inf).amax(1)
                scope = direct, options, pooled
            logits = self.evidence(logits, features, questions, routes, scores, valid, recall, scope)
            if return_evidence:
                return logits, scores if recall is None else recall
        return (logits, features) if return_features else logits


class ScanRuntime:
    def __init__(self, weights: Path, base: Path, *, device="cpu", unpack, release_id):
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()
        for name, expected in BASE_FILES.items():
            if name.startswith("tokenizer/"):
                with (base / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Unexpected tokenizer file: {name}")
        with safe_open(weights, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            self.architecture = metadata.get("architecture")
            expected = {MODEL_ID: TECH_METADATA, V32_MODEL_ID: RELEASE_METADATA}.get(release_id)
            if metadata != expected:
                raise ValueError("Scan release ID and features do not match")
            self.model_id = release_id
            tensors = {name: source.get_tensor(name) for name in source.keys()}
        wide = self.architecture in (WIDE, EVIDENCE)
        word, shape = (WIDE_WORD, WIDE_SHAPE) if wide else (WORD, SHAPE)
        if unpack:
            raw = tensors
            tensors = {"words": unpack(raw, "words", torch.Size((256000, word))),
                       "shapes": unpack(raw, "shapes", torch.Size((65536, shape))),
                       "boundaries": unpack(raw, "boundaries", torch.Size((256000,)))}
        marker_type = torch.bool if self.architecture == 'laya-scan-2' else torch.int32
        if (tensors["words"].shape != (256000, word) or tensors["shapes"].shape != (65536, shape)
                or tensors["boundaries"].shape != (256000,) or tensors["boundaries"].dtype != marker_type
                or any(value.dtype != torch.float32 for name, value in tensors.items() if name != "boundaries")):
            raise ValueError("Invalid scan tables or precision")
        self.model = LayaScan(tensors["words"], tensors["shapes"], tensors["boundaries"], wide=wide)
        if self.architecture == EXTENDED:
            self.model.extend_context()
        if 'history' in metadata and (metadata['history'] != 'speaker-v1' or self.architecture != EVIDENCE
                                      or len(metadata.get('message_question', '')) != 64):
            raise ValueError('Unexpected Scan speaker attribution')
        if self.architecture == EVIDENCE:
            self.model.enable_evidence()
            if metadata.get('objective') == 'margin-v1':
                self.model.evidence.enable_margin()
            if 'background' in metadata:
                if metadata['background'] != 'context-v1':
                    raise ValueError('Unexpected Scan background correction')
                self.model.evidence.enable_background()
            if 'recall' in metadata:
                if metadata['recall'] != 'recall-v1':
                    raise ValueError('Unexpected Scan recall correction')
                self.model.evidence.enable_recall()
            if 'history' in metadata:
                self.model.evidence.enable_speaker()
            if 'roles' in metadata:
                from .jev_role_head import RoleHead

                self.model.roles = RoleHead(contacts='contacts' in metadata,
                                            technical=metadata.get('contacts') == TECH_METADATA['contacts'])
        if unpack:
            tensors.update({name: unpack(raw, name, value.shape)
                            for name, value in self.model.state_dict().items() if name not in tensors})
            if any(not torch.isfinite(value).all() for value in tensors.values()):
                raise ValueError("Nonfinite Scan weights")
        self.model.load_state_dict(tensors, strict=True, assign=True)
        self.model.requires_grad_(False).eval().to(self._device)
        self.tokenizer = load_tokenizer(base, cache=False, glyphs=True)
        if self.model.roles is not None:
            from .jev_roles import token_roles

            self.tokenizer.role_mapper = partial(token_roles, contacts=self.model.roles.contact is not None)
        if 'history' in metadata:
            self.tokenizer.evidence_scope = partial(speaker_scope, signature=metadata['message_question'])
            if self._device.type == 'cpu':
                from .jev_shared import _enable_cpu_linear

                _enable_cpu_linear(self.model)

    def compile(self, request):
        return compile_request(request, self.tokenizer)

    @torch.inference_mode()
    def score(self, prompt):
        if prompt.glyphs is None or len(prompt.glyphs) + 1 != len(prompt.state):
            raise ValueError("Expected one glyph span per state token")
        with self._lock:
            ids = torch.tensor([prompt.state], dtype=torch.long, device=self._device)
            glyphs = glyph_vectors(self.model.shapes, prompt.glyphs)
            packed = pack_questions(prompt.heads, self._device, routes=self.architecture == EVIDENCE)
            queries = self.model.questions(packed)
            scope = None
            if prompt.evidence_scope is not None and self.tokenizer.evidence_scope is not None:
                direct, options = prompt.evidence_scope
                scope = torch.tensor([direct], device=self._device), torch.tensor(options, device=self._device)
            correction = original = None
            routes = packed[5] if len(packed) > 5 else None
            if self.model.roles is not None:
                groups = self.model.roles.match(queries, prompt.heads, prompt.option_counts)
                full = ids, glyphs, scope
                ids, glyphs, scope, correction = self.model.roles.route(
                    ids, glyphs, self.model.words, prompt, groups, scope)
                if ids is not full[0] and len(groups) != len(prompt.heads):
                    original = self.model(full[0], full[1].unsqueeze(0), queries, routes=routes, scope=full[2])[0]
            logits = self.model(ids, glyphs.unsqueeze(0), queries, routes=routes, scope=scope)[0]
            if correction is not None:
                logits = self.model.roles.adjust(logits, *correction)
            if original is not None:
                selected = [index for _, positions in groups for index in positions]
                original[selected] = logits[selected]
                logits = original
            return [row.softmax(-1).tolist() for row in logits.split(prompt.option_counts)]
