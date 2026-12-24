import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from server import jev, jev_release
from server.config import Settings
from server.main import create_app


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("MODEL_VERSION", "MODEL_PRECISION", "PRELOAD", "JEV_BASE_DIR", "JEV_ADAPTER_DIR",
                 "HF_REPO", "HF_ENDPOINT"):
        monkeypatch.delenv(f"LAYA_{name}", raising=False)
    monkeypatch.setenv("LAYA_AUTO_DOWNLOAD", "0")
    monkeypatch.setattr(jev_release, "hf_hub_download", Mock(side_effect=AssertionError("Unexpected download")))


@pytest.mark.parametrize("name,value", [
    ("LAYA_MODEL_VERSION", "v2.3"), ("LAYA_MODEL_VERSION", "v3.1"), ("LAYA_MODEL_VERSION", "v3.3-local"),
    ("LAYA_MODEL_PRECISION", "auto"), ("LAYA_PRELOAD", "fp8,int4"),
    ("LAYA_JEV_BASE_DIR", "base"), ("LAYA_JEV_ADAPTER_DIR", "adapter"),
])
def test_rejects_incompatible_configuration(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError):
        jev_release.prepare_release(tmp_path, "cpu")


@pytest.mark.parametrize("endpoint", ["http://example.invalid", "https://user@example.invalid",
                                      "https://:password@example.invalid", "https://example.invalid/?q=1"])
def test_rejects_unsafe_download_endpoint(tmp_path, monkeypatch, endpoint):
    monkeypatch.setenv("LAYA_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("LAYA_HF_ENDPOINT", endpoint)
    with pytest.raises(RuntimeError, match="LAYA_HF_ENDPOINT"):
        jev_release.prepare_release(tmp_path, "cpu")


@pytest.mark.parametrize("version", ["v3.3", "v3.2", "v3.0"])
@pytest.mark.parametrize("precision", ["fp8", "int8", "int4"])
def test_removed_precision_rejected_before_download_or_cache(tmp_path, monkeypatch, version, precision):
    monkeypatch.setenv("LAYA_AUTO_DOWNLOAD", "1")
    monkeypatch.setenv("LAYA_MODEL_VERSION", version)
    monkeypatch.setenv("LAYA_MODEL_PRECISION", precision)
    directory = tmp_path / version / precision
    directory.mkdir(parents=True)
    (directory / "model.safetensors").touch()
    with pytest.raises(RuntimeError, match="LAYA_MODEL_PRECISION"):
        jev_release.prepare_release(tmp_path, "cpu")
    with pytest.raises(ValueError, match="Unsupported Jev precision"):
        jev_release.load_release(directory, "cpu", version)
    jev_release.hf_hub_download.assert_not_called()


@pytest.mark.parametrize("precision", [None, "fp32", "fp16", "bf16"])
@pytest.mark.parametrize("version,revision", [("v3.3", "v3.3"), ("v3.2", "v3.2"), ("v3.0", "v3.0-variants")])
def test_downloads_only_selected_precision_and_reuses_cache(tmp_path, monkeypatch, precision, version, revision):
    monkeypatch.setenv("LAYA_AUTO_DOWNLOAD", "1")
    if version != "v3.3":
        monkeypatch.setenv("LAYA_MODEL_VERSION", version)
    if precision is None:
        precision = "fp32"
    else:
        monkeypatch.setenv("LAYA_MODEL_PRECISION", precision)
    root = tmp_path / version
    downloaded = []
    expected_revision = revision

    def download(repo, name, *, endpoint, revision, local_dir, token):
        assert repo == "x6nux/laya-ad" and endpoint == "https://huggingface.co"
        assert revision == expected_revision and token is False
        assert local_dir == root and name.startswith(precision + "/")
        downloaded.append(name)
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        return str(target)

    load = Mock()
    monkeypatch.setattr(jev_release, "hf_hub_download", download)
    monkeypatch.setattr(jev_release, "load_release", load)
    assert jev_release.prepare_release(tmp_path, "cpu") is load.return_value
    load.assert_called_once_with(root / precision, "cpu", version)
    assert jev_release.prepare_release(tmp_path, "cpu") is load.return_value
    expected = {"model.safetensors", "jev_config.json", "VERSION.txt", "MODEL_ID.txt", "PRECISION.txt",
                "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"}
    if version == "v3.0":
        expected.update({"encoder/config.json", "rl_agent_config.json"})
    assert sorted(downloaded) == sorted(f"{precision}/{name}" for name in expected)
    hashes = jev_release.release_files(precision, version)
    assert hashes["MODEL_ID.txt"] == hashlib.sha256(f"laya-ad-{version}\n".encode()).hexdigest()
    assert all(len(bytes.fromhex(digest)) == 32 for digest in hashes.values())


@pytest.mark.parametrize("version", ["v3.3", "v3.2", "v3.0"])
def test_corrupt_weight_rejected_before_model_creation(tmp_path, monkeypatch, version):
    monkeypatch.setenv("LAYA_MODEL_VERSION", version)
    monkeypatch.setenv("LAYA_MODEL_PRECISION", "fp32")
    directory = tmp_path / version / "fp32"
    hashes = jev_release.release_files("fp32", version)
    for name in hashes:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        if name != "model.safetensors":
            hashes[name] = hashlib.sha256(b"").hexdigest()
    monkeypatch.setattr(jev_release, "release_files", lambda precision, version: hashes)
    build, load, scan = Mock(), Mock(), Mock()
    monkeypatch.setattr("laya.common.build_model", build)
    monkeypatch.setattr(jev_release, "load_file", load)
    monkeypatch.setattr("server.jev_scan.safe_open", scan)
    with pytest.raises(ValueError, match=r"Mismatched .*model\.safetensors"):
        jev_release.prepare_release(tmp_path, "cpu")
    build.assert_not_called()
    load.assert_not_called()
    scan.assert_not_called()


def test_scan_boundaries_must_remain_int32():
    markers = torch.tensor([0, 3, 1, 2], dtype=torch.int32)
    assert jev_release.unpack_weight({"boundaries": markers}, "boundaries", markers.shape) is markers
    with pytest.raises(ValueError, match="int32"):
        jev_release.unpack_weight({"boundaries": markers.float()}, "boundaries", markers.shape)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.int8, torch.uint8])
def test_low_precision_tensor_cannot_be_relabelled(dtype):
    raw = {"weight": torch.zeros(2, 3, dtype=dtype)}
    with pytest.raises(ValueError, match="precision"):
        jev_release.unpack_weight(raw, "weight", raw["weight"].shape)


def test_weight_shape_must_match():
    with pytest.raises(ValueError, match="shape"):
        jev_release.unpack_weight({"weight": torch.zeros(2, 3)}, "weight", (3, 2))


@pytest.mark.parametrize("device,affinity,files,env,expected", [
    ("cpu", 12, {"cpu.max": "250000 100000"}, {}, 2),
    ("cpu", 12, {"cpu/cpu.cfs_quota_us": "50000", "cpu/cpu.cfs_period_us": "100000"}, {}, 1),
    ("cpu", 12, {"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, {}, None),
    ("cpu", 6, {}, {}, 6),
    ("cpu", 12, {"cpu.max": "max 100000"}, {}, None),
    ("cpu", 12, {"cpu.max": "1000000 100000"}, {}, None),
    ("cpu", 12, {}, {"LAYA_CPU_THREADS": "4"}, 4),
    ("cpu", 2, {"cpu.max": "100000 100000"}, {"LAYA_CPU_THREADS": "10"}, 10),
    ("cpu", 2, {}, {"LAYA_CPU_THREADS": "8"}, None),
    ("cpu", 2, {}, {"OMP_NUM_THREADS": "3"}, None),
    ("cpu", 2, {}, {"MKL_NUM_THREADS": "3"}, None),
    ("cuda:0", 2, {}, {"LAYA_CPU_THREADS": "4"}, None),
    (None, 2, {}, {}, None),
])
def test_cpu_threads(tmp_path, monkeypatch, device, affinity, files, env, expected):
    for name in ("LAYA_CPU_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name, value in files.items():
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_text(value, encoding="ascii")
    monkeypatch.setattr(jev_release.os, "sched_getaffinity", lambda pid: range(affinity), raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    get_threads, set_threads = Mock(return_value=8), Mock()
    monkeypatch.setattr(torch, "get_num_threads", get_threads)
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    jev_release._configure_cpu_threads(device, tmp_path)
    if device != "cpu":
        get_threads.assert_not_called()
    if expected is None:
        set_threads.assert_not_called()
    else:
        set_threads.assert_called_once_with(expected)


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "auto"])
def test_rejects_invalid_cpu_thread_override(tmp_path, monkeypatch, value):
    monkeypatch.setenv("LAYA_CPU_THREADS", value)
    monkeypatch.setattr(torch, "get_num_threads", Mock(return_value=8))
    set_threads = Mock()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    with pytest.raises(RuntimeError, match="LAYA_CPU_THREADS must be a positive integer"):
        jev_release._configure_cpu_threads("cpu", tmp_path)
    set_threads.assert_not_called()


@pytest.fixture
def settings(tmp_path):
    return Settings("admin", PasswordHasher().hash("local-test-only"), tmp_path / "db.sqlite3",
                    1, tmp_path / "models", "cpu", tmp_path / "frontend")


def authorize(client):
    credentials = {"username": "admin", "password": "local-test-only"}
    assert client.post("/internal/auth/login", json=credentials).status_code == 200
    csrf = {"X-CSRF-Token": client.cookies["laya_csrf"]}
    created = client.post("/internal/api-keys", headers=csrf, json={"name": "offline"})
    assert created.status_code == 201
    client.headers["Authorization"] = "Bearer " + created.json()["key"]


REQUEST = {"model": "laya-ad-v3.3", "state": {"text": "<note>hello</note>"}, "questions": {
    "is_ad": {"type": "choice", "instructions": "Check for ads", "criteria": {"ad": "Promotion", "clean": "Chat"}},
    "severity": {"type": "score", "criteria": ["Safe", "Review", "Block"]},
    "flag": {"type": "noul"},
}}


def test_offline_legacy_files_do_not_make_release_ready(settings):
    legacy = settings.model_dir / "laya-v2.3-fp32"
    legacy.mkdir(parents=True)
    for name in ("model.safetensors", "dual_config.json", "config.json", "tokenizer.json"):
        (legacy / name).touch()
    (legacy / "MODEL_ID.txt").write_text(legacy.name, encoding="utf-8")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        authorize(client)
        assert client.get("/v1/models").json() == {"models": []}
        assert client.post("/v1/systemone", json=REQUEST).status_code == 503


@pytest.mark.parametrize("model,other,date", [
    ("laya-ad-v3.3", "laya-ad-v3.2", "2026-12-24"),
    ("laya-ad-v3.2", "laya-ad-v3.3", "2026-12-23"),
    ("laya-ad-v3.0", "laya-ad-v3.2", "2026-12-20"),
])
def test_authenticated_jev_only_api(settings, monkeypatch, model, other, date):
    request = dict(REQUEST, model=model)
    tokenizer = jev.LayaTokenizer(SimpleNamespace(
        encode=lambda text, add_special_tokens: list(map(ord, text)),
        cls_token_id=1, sep_token_id=2, mask_token_id=3, pad_token_id=0,
    ))
    score = Mock(return_value=[[0.95, 0.05], [0.25, 0.5, 0.25], [0.1, 0.9]])
    engine = SimpleNamespace(model_id=model, tokenizer=tokenizer, score=score)
    monkeypatch.setattr(jev_release, "prepare_release", lambda root, device: engine)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/models").status_code == 401
        assert client.post("/v1/systemone", json=request).status_code == 401
        authorize(client)
        assert client.get("/internal/models").json() == {"models": [model]}
        listed, = client.get("/v1/models").json()["models"]
        assert listed["name"] == model and listed["release_date"] == date
        for payload in (dict(request, model="auto"), dict(request, model="laya-v2.3-fp32"),
                        dict(request, model="laya-ad-v3.1"), dict(request, model="laya-ad-v3.3-local"),
                        {key: value for key, value in request.items() if key != "model"}, dict(request, max_len=384)):
            assert client.post("/v1/systemone", json=payload).status_code == 422
        rejected = client.post("/v1/systemone", json=dict(request, model=other))
        assert rejected.status_code == 422 and rejected.json()["detail"]["code"] == "MODEL_MISMATCH"
        csrf = {"X-CSRF-Token": client.cookies["laya_csrf"]}
        assert client.post("/internal/playground", json=dict(request, model=other), headers=csrf).status_code == 422
        too_long = client.post("/v1/systemone", json=dict(request, state="x" * 8193))
        assert too_long.status_code == 400 and too_long.json()["detail"]["code"] == "max_tokens_exceeded"
        response = client.post("/v1/systemone", json=request)
        assert response.status_code == 200
        body = response.json()
        assert body["model"] == model and body["usage"]["output_tokens"] == 0
        assert body["answers"]["is_ad"]["probabilities"]["ad"] == 0.95
        assert body["answers"]["severity"]["score"] == 1
        assert body["answers"]["flag"]["noul"] == 0.9
        score.assert_called_once()
