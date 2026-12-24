"""Jev text requests for the Laya v3 runtime."""

import json
import math
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


MODEL_ID = "laya-ad-v3.3"
V32_MODEL_ID = "laya-ad-v3.2"
V30_MODEL_ID = "laya-ad-v3.0"
question_cache_owner = ContextVar("question_cache_owner", default=None)
STATE_BUDGET = 8192
QUESTION_BUDGET = 8192
MAX_OPTIONS = 255
INVALID_UTF8 = "JSON strings and object keys must be valid UTF-8"
Content = str | dict[str, Any] | list[Any]


class QuestionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    instructions: Content | None = None


class Noul(QuestionBase):
    type: Literal["noul"]
    criteria: dict[Literal["true", "false"], Content | None] | None = None


class Choice(QuestionBase):
    type: Literal["choice"]
    criteria: Annotated[dict[str, Content | None], Field(min_length=1, max_length=MAX_OPTIONS)]


class Score(QuestionBase):
    type: Literal["score"]
    criteria: Annotated[list[Content], Field(min_length=1, max_length=10)]


Question = Annotated[Noul | Choice | Score, Field(discriminator="type")]


class JevRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: Literal[MODEL_ID, V32_MODEL_ID, V30_MODEL_ID]
    state: Content
    questions: Annotated[dict[str, Question], Field(min_length=1)]


class InvalidContent(ValueError):
    pass


class TokenLimit(ValueError):
    pass


class ModelMismatch(ValueError):
    pass


def engine_model_id(engine) -> str:
    return getattr(engine, "model_id", MODEL_ID)


def valid_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _check_content(value, depth=0):
    if isinstance(value, str):
        if not valid_utf8(value):
            raise InvalidContent(INVALID_UTF8)
    elif isinstance(value, (dict, list)):
        if depth >= 64:
            raise InvalidContent("JSON nesting exceeds 64 levels")
        for child in chain(value.keys(), value.values()) if isinstance(value, dict) else value:
            _check_content(child, depth + 1)
    elif isinstance(value, (int, float)):
        try:
            if math.isfinite(value):
                return
        except OverflowError:
            pass
        raise InvalidContent("JSON numbers must be finite")


def check_request_content(request: JevRequest) -> None:
    _check_content(request.state)
    for question_id, question in request.questions.items():
        _check_content(question_id)
        _check_content(question.instructions)
        _check_content(question.criteria)


def _text(value: Content) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass
class LayaPrompt:
    state: list[int]
    heads: list[dict]
    option_counts: list[int]
    state_tokens: int
    question_tokens: int
    glyphs: tuple[str, ...] | None = None
    evidence_scope: tuple[list[bool], list[bool]] | None = None
    roles: list[int] | None = None

    def item(self, index):
        head = self.heads[index]
        item = {**head, "input_ids": head["input_ids"] + self.state}
        if self.glyphs is not None:
            item["glyphs"] = self.glyphs
        return item

    def score(self, engine):
        return engine.score(self)


class LayaTokenizer:
    def __init__(self, tokenizer, *, glyphs=False):
        self.encode = tokenizer.encode
        self.glyphs = tokenizer if glyphs else None
        self.evidence_scope = None
        self.role_mapper = None
        self.cls = tokenizer.cls_token_id
        self.sep = tokenizer.sep_token_id
        self.mask = tokenizer.mask_token_id
        self.pad_token_id = tokenizer.pad_token_id

    def compile(self, request):
        from laya.common import QTYPES, render_options

        text = _text(request.state)
        offsets = None
        if self.glyphs is None:
            state = self.encode(text, add_special_tokens=False)
        else:
            encoded = self.glyphs(text, add_special_tokens=False, return_offsets_mapping=True)
            state = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
        if len(state) > STATE_BUDGET:
            raise TokenLimit(f"state exceeds {STATE_BUDGET} tokens")
        glyphs = None
        if offsets is not None:
            glyphs = tuple(text[start:stop].strip() for start, stop in offsets)
        heads, counts = [], []
        question_tokens = 0
        for question in request.questions.values():
            instructions = _text(question.instructions) if question.instructions is not None else ""
            header = self.encode(f"{question.type} question: {instructions}", add_special_tokens=False)
            tokens = [self.cls, *header, self.sep]
            markers = []
            for option in render_options({"t": question.type, "crit": question.criteria}):
                markers.append(len(tokens))
                tokens.append(self.mask)
                tokens.extend(self.encode(" " + option, add_special_tokens=False))
            tokens.append(self.sep)
            question_tokens += len(tokens) + 1
            if question_tokens > QUESTION_BUDGET:
                raise TokenLimit(f"questions and template exceed {QUESTION_BUDGET} tokens")
            heads.append({"input_ids": tokens, "markers": markers, "qtype": QTYPES[question.type]})
            counts.append(len(markers))
        roles = None
        if self.role_mapper is not None and offsets is not None:
            roles = self.role_mapper(request.state, text, offsets)
        scope = None
        if self.evidence_scope is not None and offsets is not None:
            scope = (self.evidence_scope(request, offsets, counts) if roles is None else
                     self.evidence_scope(request, offsets, counts, roles=roles))
        return LayaPrompt(state + [self.sep], heads, counts, len(state), question_tokens, glyphs, scope, roles)


def compile_request(request: JevRequest, tokenizer: LayaTokenizer) -> LayaPrompt:
    check_request_content(request)
    return tokenizer.compile(request)


def _answer(question: Question, values: list[float], count: int) -> dict:
    if len(values) != count or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Invalid decision probabilities")
    total = math.fsum(values)
    if not math.isclose(total, 1, abs_tol=1e-4):
        raise ValueError("Decision probabilities do not sum to one")
    probabilities = [value / total for value in values]
    if isinstance(question, Noul):
        return {"type": "noul", "noul": probabilities[1]}
    best = max(range(count), key=probabilities.__getitem__)
    if isinstance(question, Choice):
        names = list(question.criteria)
        confidence = (count * probabilities[best] - 1) / (count - 1) if count > 1 else 1.0
        return {"type": "choice", "choice": names[best], "confidence": max(0.0, confidence),
                "probabilities": dict(zip(names, probabilities, strict=True))}
    spread = sum(abs(index - best) * prob for index, prob in enumerate(probabilities))
    uniform = sum(abs(index - (count - 1) / 2) for index in range(count)) / count
    return {"type": "score", "score": sum(index * prob for index, prob in enumerate(probabilities)),
            "confidence": max(0.0, 1 - spread / uniform) if uniform else 1.0,
            "probabilities": {str(index): prob for index, prob in enumerate(probabilities)},
            "legend": {str(index): level for index, level in enumerate(question.criteria)}}


def predict(request: JevRequest, engine) -> dict:
    model_id = engine_model_id(engine)
    if request.model != model_id:
        raise ModelMismatch(f"This server is running {model_id}")
    prompt = compile_request(request, engine.tokenizer)
    probabilities = prompt.score(engine)
    answers = {key: _answer(question, values, count) for (key, question), values, count in
               zip(request.questions.items(), probabilities, prompt.option_counts, strict=True)}
    return {"model": model_id, "answers": answers,
            "usage": {"input_tokens": prompt.state_tokens + prompt.question_tokens, "output_tokens": 0}}
