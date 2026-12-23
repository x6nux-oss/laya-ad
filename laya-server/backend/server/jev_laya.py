"""Inference with the merged Laya v3 Jev weights."""

import threading
from contextlib import nullcontext

import torch

from .jev import QUESTION_BUDGET, STATE_BUDGET, LayaTokenizer


BASE_ID = "convaiinnovations/laya-multilingual"
GLYPHS = "bmp-16-v1"
PHONETICS = "bmp-pinyin-v1"
GLYPH_DIM = 256
PHONETIC_DIM = 512
BASE_FILES = {
    "encoder/config.json": "83f6916d13ef0f556ac461f28308dc2bffa7ebeadee8ec9e2db5812020ea5bb4",
    "rl_agent_config.json": "25061739243b617ad88d1219ba6f8a9c86c5881ca28df024fa2d9b3b2fcc30c6",
    "tokenizer/tokenizer_config.json": "2c0c4d82d4b4bc6b4ac40b2375e067a1645f78b381a9774248d47915f33d751f",
    "tokenizer/tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
}


def adapter_settings(last_layers):
    if type(last_layers) is not int or not 0 <= last_layers <= 22:
        raise ValueError("Invalid number of Laya encoder layers")
    return {"base_model_name_or_path": BASE_ID, "laya_protocol": "jev-v3", "last_layers": last_layers,
            "max_state_tokens": STATE_BUDGET, "max_length": STATE_BUDGET + QUESTION_BUDGET}


def load_tokenizer(directory, *, cache=False, glyphs=True):
    from transformers import AutoTokenizer

    if cache:
        raise ValueError("Serving tokenizer cannot cache request content")
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True, trust_remote_code=False)
    return LayaTokenizer(tokenizer, glyphs=glyphs)


def attach_glyphs(model, table, *, phonetics=False):
    width = GLYPH_DIM + (PHONETIC_DIM if phonetics else 0)
    if (table is None or table.shape != (65536, width) or table.dtype != torch.float32
            or not torch.isfinite(table).all() or table[0].any() or not table[:, :GLYPH_DIM].any()
            or (phonetics and not table[:, GLYPH_DIM:].any())):
        raise ValueError("Invalid Laya Jev glyph table")
    device = next(model.parameters()).device
    model.register_buffer("glyph_table", table.to(device))
    model.glyph_projection = torch.nn.Linear(width, model.encoder.config.hidden_size, bias=False, device=device)
    torch.nn.init.zeros_(model.glyph_projection.weight)
    model.jev_settings["glyphs"] = GLYPHS
    if phonetics:
        model.jev_settings["phonetics"] = PHONETICS


def attention_backend(device):
    """Exclude cuDNN SDPA for masked training and rectangular cached attention on CUDA."""
    if torch.device(device).type != "cuda":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


class LayaRuntime:
    def __init__(self, model, base_dir, device):
        from .jev_shared import SharedLaya

        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model = model.requires_grad_(False).eval().to(self._device)
        self._lock = threading.Lock()
        self.tokenizer = load_tokenizer(base_dir)
        self._cpu_shared = SharedLaya(self._model, self.tokenizer, serving=True) if self._device.type == "cpu" else None

    @torch.inference_mode()
    def score(self, prompt):
        from .jev_shared import SharedLaya

        with self._lock, attention_backend(self._device):
            items = [dict(prompt.item(index), state_tokens=prompt.state_tokens) for index in range(len(prompt.heads))]
            shared = self._cpu_shared or SharedLaya(self._model, self.tokenizer)
            logits, _ = shared.score(items)
            rows = logits.float().softmax(-1).cpu().tolist()
        return [row[:count] for row, count in zip(rows, prompt.option_counts, strict=True)]
