"""Load only the pinned, merged Laya v3 release, never legacy classifiers."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .jev import MODEL_ID
from .jev_laya import BASE_FILES, GLYPH_DIM, PHONETIC_DIM, LayaRuntime, attach_glyphs
from .jev_shared import validate_adapter

VERSION = MODEL_ID.removeprefix("laya-ad-")
REVISION = "v3.0-variants"
WEIGHTS = {
    "fp32": "b6ab91ed0e5595797e1a741f02a628ea2d3bb165bb0f2ed45ed7b89300f27c5f",
    "fp16": "dab52f4db3263cedf5600d9b49158b3cef7a0409a45b2f5ab53de0a3e8fcb007",
    "bf16": "b46e5a1924b6dbde8b405daba7256b4f8704a9429f2a0f3195e6bf1ba1570286",
    "fp8": "e795f72e65f3edf1a9f633730bc8498c52f3815540caabdf548f3034fb668925",
    "int8": "c643e7f6a0d621c1c14201de464018ba8ca98283a04aa93762d1040897e87c47",
    "int4": "610c03dee0425eb2d2c7b61844311c48ec06da1f193f0cae6996f4d3ac74eb5c",
}


def release_files(precision):
    files = {**BASE_FILES, "model.safetensors": WEIGHTS[precision],
             "jev_config.json": "9c855f20f0d3a6e706c3091130562036a00f8ba6ec8ea32cc1a47c6790d0a663"}
    for name, value in (("VERSION", VERSION), ("MODEL_ID", MODEL_ID), ("PRECISION", precision)):
        files[f"{name}.txt"] = hashlib.sha256((value + "\n").encode()).hexdigest()
    return files


def prepare_release(root: Path, device):
    if os.getenv("LAYA_MODEL_VERSION", VERSION) != VERSION:
        raise RuntimeError(f"This image requires LAYA_MODEL_VERSION={VERSION}")
    precision = os.getenv("LAYA_MODEL_PRECISION", "fp32")
    if precision not in WEIGHTS:
        raise RuntimeError("Invalid LAYA_MODEL_PRECISION")
    if any(os.getenv(name) for name in ("LAYA_PRELOAD", "LAYA_JEV_BASE_DIR", "LAYA_JEV_ADAPTER_DIR")):
        raise RuntimeError("Remove legacy preload and split model settings; use LAYA_MODEL_PRECISION")
    directory = root / VERSION / precision
    for name in release_files(precision):
        if (directory / name).is_file():
            continue
        if os.getenv("LAYA_AUTO_DOWNLOAD", "1") == "0":
            return None
        endpoint = os.getenv("LAYA_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        parsed = urlsplit(endpoint)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment):
            raise RuntimeError("LAYA_HF_ENDPOINT must be an HTTPS endpoint without credentials")
        hf_hub_download(os.getenv("LAYA_HF_REPO", "x6nux/laya-ad"), f"{precision}/{name}",
                        endpoint=endpoint, revision=REVISION, local_dir=directory.parent, token=False)
    return load_release(directory, device)


def unpack_weight(raw, name, shape):
    value = raw[name]
    if value.dtype == torch.int8:
        return value.float().mul_(raw[name + ".__scale__"].float()[:, None])
    if value.dtype == torch.uint8:
        packed = value.view(-1, 32)
        decoded = torch.empty((len(packed), 64), dtype=torch.float32)
        decoded[:, 0::2] = packed >> 4
        decoded[:, 1::2] = packed & 15
        decoded.sub_(8).mul_(raw[name + ".__scale__"].float()[:, None])
        return decoded.flatten()[:shape.numel()].view(shape)
    return value.float()


def load_release(directory: Path, device: str | None):
    from laya.common import build_model

    for name, expected in release_files(directory.name).items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Mismatched {VERSION} {directory.name} file: {name}")
    settings = json.loads((directory / "jev_config.json").read_text(encoding="utf-8"))
    validate_adapter(settings)
    config = json.loads((directory / "rl_agent_config.json").read_text(encoding="utf-8"))
    model = build_model(config, encoder_dir=str(directory / "encoder"), pretrained=False)
    model.jev_settings = settings
    raw = load_file(directory / "model.safetensors")
    table = unpack_weight(raw, "glyph_table", torch.Size((65536, GLYPH_DIM + PHONETIC_DIM)))
    attach_glyphs(model, table, phonetics=True)
    state = {name: table if name == "glyph_table" else unpack_weight(raw, name, param.shape)
             for name, param in model.state_dict().items()}
    model.load_state_dict(state, strict=True, assign=True)
    return LayaRuntime(model, directory, device)
