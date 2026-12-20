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
    ("LAYA_MODEL_VERSION", "v2.3"), ("LAYA_MODEL_PRECISION", "auto"), ("LAYA_PRELOAD", "fp8,int4"),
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


@pytest.mark.parametrize("precision", [None, "fp32", "fp16", "bf16", "fp8", "int8", "int4"])
def test_downloads_only_selected_precision_and_reuses_cache(tmp_path, monkeypatch, precision):
    monkeypatch.setenv("LAYA_AUTO_DOWNLOAD", "1")
    if precision is None:
        precision = "fp8"
    else:
        monkeypatch.setenv("LAYA_MODEL_PRECISION", precision)
    root = tmp_path / jev_release.VERSION
    downloaded = []

    def download(repo, name, *, endpoint, revision, local_dir, token):
        assert repo == "x6nux/laya-ad" and endpoint == "https://huggingface.co"
        assert revision == jev_release.REVISION != "main" and token is False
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
    load.assert_called_once_with(root / precision, "cpu")
    assert jev_release.prepare_release(tmp_path, "cpu") is load.return_value
    assert sorted(downloaded) == sorted(f"{precision}/{name}" for name in jev_release.release_files(precision))


def test_corrupt_weight_rejected_before_model_creation(tmp_path, monkeypatch):
    monkeypatch.setenv("LAYA_MODEL_PRECISION", "fp32")
    directory = tmp_path / jev_release.VERSION / "fp32"
    hashes = jev_release.release_files("fp32")
    for name in hashes:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        if name != "model.safetensors":
            hashes[name] = hashlib.sha256(b"").hexdigest()
    monkeypatch.setattr(jev_release, "release_files", lambda precision: hashes)
    build, load = Mock(), Mock()
    monkeypatch.setattr("laya.common.build_model", build)
    monkeypatch.setattr(jev_release, "load_file", load)
    with pytest.raises(ValueError, match=r"Mismatched .*model\.safetensors"):
        jev_release.prepare_release(tmp_path, "cpu")
    build.assert_not_called()
    load.assert_not_called()


def test_int4_high_nibble_first_per_group_scale_and_padding():
    packed = torch.full((64,), 0x88, dtype=torch.uint8)
    packed[0], packed[32] = 0x1F, 0xA9
    raw = {"weight": packed, "weight.__scale__": torch.tensor([0.5, 2], dtype=torch.float16)}
    expected = torch.tensor([-3.5, 3.5] + [0] * 62 + [4]).view(5, 13)
    torch.testing.assert_close(jev_release.unpack_weight(raw, "weight", expected.shape), expected)


def test_int8_per_row_scale():
    raw = {"weight": torch.tensor([[127, 0, -127], [-1, 1, 2]], dtype=torch.int8),
           "weight.__scale__": torch.tensor([0.5, 2], dtype=torch.float16)}
    expected = torch.tensor([[63.5, 0, -63.5], [-2, 2, 4]])
    torch.testing.assert_close(jev_release.unpack_weight(raw, "weight", expected.shape), expected)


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


REQUEST = {"model": "laya-ad-v3.0", "state": {"text": "<note>hello</note>"}, "questions": {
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


def test_authenticated_jev_only_api(settings, monkeypatch):
    tokenizer = jev.LayaTokenizer(SimpleNamespace(
        encode=lambda text, add_special_tokens: list(map(ord, text)),
        cls_token_id=1, sep_token_id=2, mask_token_id=3, pad_token_id=0,
    ))
    score = Mock(return_value=[[0.95, 0.05], [0.25, 0.5, 0.25], [0.1, 0.9]])
    engine = SimpleNamespace(tokenizer=tokenizer, score=score)
    monkeypatch.setattr(jev_release, "prepare_release", lambda root, device: engine)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/models").status_code == 401
        assert client.post("/v1/systemone", json=REQUEST).status_code == 401
        authorize(client)
        assert [row["name"] for row in client.get("/v1/models").json()["models"]] == [REQUEST["model"]]
        for payload in (dict(REQUEST, model="auto"), dict(REQUEST, model="laya-v2.3-fp32"),
                        {key: value for key, value in REQUEST.items() if key != "model"}, dict(REQUEST, max_len=384)):
            assert client.post("/v1/systemone", json=payload).status_code == 422
        too_long = client.post("/v1/systemone", json=dict(REQUEST, state="x" * 8193))
        assert too_long.status_code == 400 and too_long.json()["detail"]["code"] == "max_tokens_exceeded"
        response = client.post("/v1/systemone", json=REQUEST)
        assert response.status_code == 200
        body = response.json()
        assert body["model"] == REQUEST["model"] and body["usage"]["output_tokens"] == 0
        assert body["answers"]["is_ad"]["probabilities"]["ad"] == 0.95
        assert body["answers"]["severity"]["score"] == 1
        assert body["answers"]["flag"]["noul"] == 0.9
        score.assert_called_once()
