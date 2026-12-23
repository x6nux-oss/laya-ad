"""Load only the pinned, merged Laya v3 release, never legacy classifiers."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .jev import MODEL_ID, V30_MODEL_ID
from .jev_laya import BASE_FILES, GLYPH_DIM, PHONETIC_DIM, LayaRuntime, attach_glyphs
from .jev_scan import EVIDENCE, ScanRuntime
from .jev_shared import validate_adapter

VERSION = MODEL_ID.removeprefix("laya-ad-")
V30_VERSION = V30_MODEL_ID.removeprefix("laya-ad-")
REVISION = VERSION
REVISIONS = {VERSION: REVISION, V30_VERSION: "v3.0-variants"}
WEIGHTS = {
    "fp32": "f47114d8aa1830c06e20efc51ba6228daacc4a8d51443162138a0a3f80de2693",
    "fp16": "94e45177d862505e32fad2c5d0730fa9b302595a545da997e1f17c97abc7ccbf",
    "bf16": "f9145fb703a7b5e2c8d0f3a8d9d879de7a49cf047df492d285151143685c2868",
    "fp8": "05f86c6ca3ae4e903fa1f36dad37d2630934143d4a259aa7157efcf5f76a5071",
    "int8": "2d955c1dc5e828677192616137ebb3e27919ba62618b5d810572b25162d005bd",
    "int4": "a9a3bd54340dcf9303205969781ec536f319fd6e089ccd2c1bf02bb36a7408b4",
}
V30_WEIGHTS = {
    "fp32": "b6ab91ed0e5595797e1a741f02a628ea2d3bb165bb0f2ed45ed7b89300f27c5f",
    "fp16": "dab52f4db3263cedf5600d9b49158b3cef7a0409a45b2f5ab53de0a3e8fcb007",
    "bf16": "b46e5a1924b6dbde8b405daba7256b4f8704a9429f2a0f3195e6bf1ba1570286",
    "fp8": "e795f72e65f3edf1a9f633730bc8498c52f3815540caabdf548f3034fb668925",
    "int8": "c643e7f6a0d621c1c14201de464018ba8ca98283a04aa93762d1040897e87c47",
    "int4": "610c03dee0425eb2d2c7b61844311c48ec06da1f193f0cae6996f4d3ac74eb5c",
}


def release_files(precision, version=VERSION):
    if version == VERSION:
        files = {name: digest for name, digest in BASE_FILES.items() if name.startswith("tokenizer/")}
        files["model.safetensors"] = WEIGHTS[precision]
        files["jev_config.json"] = "bf3703f81ba5984fb23bbbbdd307fd79fd35fe24a14277dfe4ffa334be3c8a43"
    elif version == V30_VERSION:
        files = {**BASE_FILES, "model.safetensors": V30_WEIGHTS[precision],
                 "jev_config.json": "9c855f20f0d3a6e706c3091130562036a00f8ba6ec8ea32cc1a47c6790d0a663"}
    else:
        raise RuntimeError("Invalid LAYA_MODEL_VERSION")
    for name, value in (("VERSION", version), ("MODEL_ID", f"laya-ad-{version}"), ("PRECISION", precision)):
        files[f"{name}.txt"] = hashlib.sha256((value + "\n").encode()).hexdigest()
    return files


def prepare_release(root: Path, device):
    version = os.getenv("LAYA_MODEL_VERSION", VERSION)
    if version not in REVISIONS:
        raise RuntimeError("Invalid LAYA_MODEL_VERSION")
    precision = os.getenv("LAYA_MODEL_PRECISION", "fp8")
    if precision not in WEIGHTS:
        raise RuntimeError("Invalid LAYA_MODEL_PRECISION")
    if any(os.getenv(name) for name in ("LAYA_PRELOAD", "LAYA_JEV_BASE_DIR", "LAYA_JEV_ADAPTER_DIR")):
        raise RuntimeError("Remove legacy preload and split model settings; use LAYA_MODEL_PRECISION")
    directory = root / version / precision
    for name in release_files(precision, version):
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
                        endpoint=endpoint, revision=REVISIONS[version], local_dir=directory.parent, token=False)
    return load_release(directory, device, version)


def unpack_weight(raw, name, shape):
    value = raw[name]
    if name == "boundaries":
        if value.dtype != torch.int32:
            raise ValueError("Expected int32 Scan boundaries")
        return value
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


def _cpu_quota(root: Path) -> int | None:
    for controller in ("", "cpu", "cpu,cpuacct", "cpuacct,cpu"):
        try:
            if controller:
                directory = root / controller
                quota = int((directory / "cpu.cfs_quota_us").read_text(encoding="ascii"))
                period = int((directory / "cpu.cfs_period_us").read_text(encoding="ascii"))
            else:
                quota, period = map(int, (root / "cpu.max").read_text(encoding="ascii").split())
        except (OSError, ValueError):
            continue
        if quota > 0 and period > 0:
            return max(1, quota // period)
    return None


def _configure_cpu_threads(device: str | None, cgroup_root: Path = Path("/sys/fs/cgroup")):
    if torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")).type != "cpu":
        return
    requested = os.getenv("LAYA_CPU_THREADS") or None
    if requested is None and (os.getenv("OMP_NUM_THREADS") or os.getenv("MKL_NUM_THREADS")):
        return
    current = torch.get_num_threads()
    if requested is not None:
        threads = int(requested) if requested.isdecimal() else 0
        if threads < 1:
            raise RuntimeError("LAYA_CPU_THREADS must be a positive integer")
    else:
        try:
            available = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available = os.cpu_count()
        threads = min(current, available or current, _cpu_quota(cgroup_root) or current)
    if threads != current:
        torch.set_num_threads(threads)


def load_release(directory: Path, device: str | None, version=VERSION):
    for name, expected in release_files(directory.name, version).items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Mismatched {version} {directory.name} file: {name}")
    settings = json.loads((directory / "jev_config.json").read_text(encoding="utf-8"))
    _configure_cpu_threads(device)
    if version == VERSION:
        if settings.get("architecture") != EVIDENCE or settings.get("layout") != EVIDENCE:
            raise ValueError("Invalid Scan configuration")
        return ScanRuntime(directory / "model.safetensors", directory, device=device, unpack=unpack_weight)

    from laya.common import build_model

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
    engine = LayaRuntime(model, directory, device)
    engine.model_id = V30_MODEL_ID
    return engine
