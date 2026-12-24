"""Separate reference examples from evidence about the sender in Scan Wide."""

import torch
from torch import nn
from torch.nn import functional as functional

from .jev_roles import AD_REFERENCE, CLEAN_REFERENCE, LINKED, MESSAGE, PROFILE, STICKER


class IntentHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.12), nn.Linear(384, 96), nn.GELU())
        self.local = nn.Sequential(nn.Linear(288, 96), nn.GELU())
        self.classify = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 3))

    def forward(self, inputs, valid):
        hidden = self.project(inputs) * valid.unsqueeze(-1)
        padded = functional.pad(hidden, (0, 0, 1, 1))
        hidden = hidden + self.local(torch.cat((padded[:, :-2], hidden, padded[:, 2:]), -1))
        peak = hidden.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        mean = (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(-1, keepdim=True)
        return self.classify(torch.cat((peak, mean), -1)).float()


class RoleHead(IntentHead):
    def __init__(self, *, contacts=False, technical=False):
        super().__init__()
        self.register_buffer('anchors', torch.zeros(18, 256))
        self.contact = IntentHead() if contacts else None
        self.technical = technical

    def match(self, queries, heads, counts):
        from laya.common import QTYPES

        distance = (queries[:, None].float() - self.anchors).square().mean(-1)
        errors, nearest = distance.min(-1)
        slots = torch.where(nearest >= 16, nearest - 6, nearest).masked_fill(errors > 0.01, -1).tolist()
        groups = []
        cursor = 0
        for head, count in zip(heads, counts, strict=True):
            group = slots[cursor:cursor + count]
            ordered = sorted(group)
            if ((head['qtype'] == QTYPES['choice'] and ordered in (list(range(8)), [8, 9], [10, 11]))
                    or (head['qtype'] == QTYPES['score'] and ordered == [12, 13, 14, 15])):
                groups.append((ordered[0], [cursor + group.index(slot) for slot in ordered]))
            cursor += count
        return groups

    @staticmethod
    def reference_bias(words, roles):
        target = words[(roles == MESSAGE) | (roles == PROFILE)]
        if not len(target):
            return 0.0
        def similarity(role):
            examples = words[roles == role]
            if not len(examples):
                return 0.0
            return functional.cosine_similarity(target.mean(0), examples.mean(0), dim=0).relu()
        return 0.04 * (similarity(AD_REFERENCE) - similarity(CLEAN_REFERENCE))

    def route(self, ids, glyphs, table, prompt, groups, scope):
        if not prompt.roles or len(prompt.roles) != ids.size(1) or prompt.roles[-1] != 0:
            raise ValueError('Expected aligned Scan roles including the separator')
        if not groups:
            return ids, glyphs, scope, None
        roles = torch.tensor(prompt.roles, device=ids.device)
        sticker = STICKER in prompt.roles
        linked = LINKED in prompt.roles
        if sticker:
            roles.masked_fill_(roles == STICKER, MESSAGE)
        if linked:
            roles.masked_fill_(roles == LINKED, PROFILE)
        bias = 0.0
        if max(prompt.roles) >= AD_REFERENCE:
            bias = self.reference_bias(table[ids[0]], roles)
            direct = roles < AD_REFERENCE
            ids, glyphs, roles = ids[:, direct], glyphs[direct], roles[direct]
            if scope is not None:
                scope = scope[0][:, direct], scope[1]
        mapping = dict(groups)
        if (not (sticker or MESSAGE in prompt.roles) or 10 not in mapping or len(mapping) != len(groups)
                or scope is not None or ids.size(1) - 1 > 1024):
            return ids, glyphs, scope, None
        tokens = torch.cat((table[ids[0]], glyphs), -1)
        sources = [MESSAGE, PROFILE] if linked or PROFILE in prompt.roles else [MESSAGE]
        sections = [tokens[roles == role] for role in sources]
        batch = nn.utils.rnn.pad_sequence(sections, batch_first=True)
        sizes = torch.tensor([len(section) for section in sections], device=ids.device)
        valid = torch.arange(batch.size(1), device=ids.device) < sizes[:, None]
        output = self(batch, valid)
        message, discussion = output[0, 0], output[0, 2]
        profile = output[1, 1] if len(sources) == 2 else message.new_tensor(-30.0)
        if self.contact is not None and (sticker or linked):
            specialized = self.contact(batch, valid)
            offer = message.new_tensor(0.)
            if linked:
                profile = specialized[1, 1]
                offer = profile.minimum(output[1, 1])
            if sticker:
                message, discussion = specialized[0, 0], specialized[0, 2]
                if self.technical and linked:
                    neutral = -message.maximum(profile) - 3
                    agreement = (output[1, 1] < 0) & (neutral > 0)
                    discussion = torch.where(agreement, discussion.maximum(neutral), discussion)
            elif self.technical:
                discussion = discussion.maximum(specialized[0, 2])
                direct = specialized[0, 0]
                message = torch.where(discussion > 0, direct, message.maximum(direct))
                prior = output[1, 1]
                conflict = (profile * prior < 0) & (profile.abs().minimum(prior.abs()) > 3)
                if conflict:
                    if message <= 0:
                        return ids, glyphs, scope, None
                    profile = offer
            if sticker or self.technical:
                offer = offer.maximum(message)
            discussion = torch.where(offer > 0, discussion.maximum(offer), discussion)
        return ids, glyphs, scope, (mapping, message, profile, discussion, bias)

    @staticmethod
    def adjust(logits, mapping, message, profile, discussion, bias):
        positive, negative = mapping[10]
        margin = logits[positive] - logits[negative]
        evidence = message.maximum(profile)
        weight = ((discussion + 1) * 2).sigmoid()
        if 0 in mapping and 12 in mapping:
            none = logits[mapping[0]].softmax(0)[2]
            harmless = logits[mapping[12]].softmax(0)[0]
            no_pitch = ((-message - 3.25) * 4).sigmoid()
            agreement = ((none.maximum(no_pitch).minimum(harmless) - 0.75) * 30).sigmoid()
            weight = weight.maximum(agreement * ((-evidence - 1.5) * 5).sigmoid())
        target = torch.where(evidence > 0, margin.maximum(2 * evidence), 2 * evidence)
        adjusted = torch.lerp(margin, target, weight) + bias
        clean = weight * (-adjusted).sigmoid()
        result = logits.clone()
        for key, positions in mapping.items():
            if key == 10:
                delta = (adjusted - margin) / 2
                result[positions[0]] += delta
                result[positions[1]] -= delta
            else:
                preferred = positions[{0: 2, 8: 1, 12: 0}[key]]
                gap = logits[positions].amax() - logits[preferred]
                result[preferred] += clean * (gap + 5)
        return result
