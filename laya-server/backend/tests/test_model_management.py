"""模型下载与多精度缓存：锁、幂等、LRU。"""
import io
import shutil
import threading
import time
import urllib.request

import pytest
import torch

from server import ad_classifier
from server.ad_classifier import AdClassifierPredictor, MultiPrecisionPredictor
from server.model_manager import ModelManager


@pytest.mark.parametrize("endpoint,token,authorization", [
    ("https://huggingface.co", "fixture-token", "Bearer fixture-token"),
    ("https://HUGGINGFACE.CO:443", "fixture-token", "Bearer fixture-token"),
    ("https://huggingface.co", "", None),
    ("https://mirror.example", "fixture-token", None),
    ("http://huggingface.co", "fixture-token", None),
    ("https://huggingface.co:8443", "fixture-token", None),
])
def test_fetch_scopes_token_to_initial_hugging_face_request(
        tmp_path, monkeypatch, endpoint, token, authorization):
    monkeypatch.setenv("LAYA_HF_ENDPOINT", endpoint)
    monkeypatch.setenv("HF_TOKEN", token)

    def open_request(request, timeout):
        assert request.get_header("Authorization") == authorization
        for target in ("https://huggingface.co/file", "https://cdn.example/file"):
            redirect = urllib.request.HTTPRedirectHandler().redirect_request(
                request, None, 302, "Found", {}, target)
            assert not redirect.has_header("Authorization")
        return io.BytesIO(b"model")

    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    destination = tmp_path / "model.safetensors"
    ModelManager(tmp_path, None)._fetch("fp8", destination.name, destination)
    assert destination.read_bytes() == b"model"


def test_download_returns_when_worker_is_noop(tmp_path, monkeypatch):
    manager = ModelManager(tmp_path, None)
    monkeypatch.setattr(manager, "_run", lambda precision: None)
    result = {}
    worker = threading.Thread(target=lambda: result.update(manager.download("fp8")), daemon=True)
    worker.start()
    worker.join(2)
    assert not worker.is_alive(), "download() deadlocked on its non-reentrant lock"
    assert result["accepted"] is True


def test_has_variant_checks_version_and_precision(tmp_path):
    manager = ModelManager(tmp_path, None)
    assert manager.has_variant("fp8") is False
    variant = tmp_path / f"laya-{manager.version}-fp8"
    variant.mkdir()
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        (variant / name).write_text("x", encoding="utf-8")
    assert manager.has_variant("fp8") is True
    assert manager.has_variant("int4") is False


class FakePredictor:
    created: list[str] = []

    def __init__(self, model_dir, device):
        FakePredictor.created.append(str(model_dir))
        time.sleep(0.05)

    def predict(self, *args, **kwargs):
        raise NotImplementedError


def _variant(root, model_id, precision):
    directory = root / model_id
    directory.mkdir()
    (directory / "model.safetensors").write_text("x", encoding="utf-8")
    (directory / "MODEL_ID.txt").write_text(model_id, encoding="utf-8")
    (directory / "PRECISION.txt").write_text(precision, encoding="utf-8")


def test_multi_precision_loads_variant_once_under_concurrency(tmp_path, monkeypatch):
    _variant(tmp_path, "laya-v2.2-fp8", "fp8")
    FakePredictor.created.clear()
    monkeypatch.setattr(ad_classifier, "AdClassifierPredictor", FakePredictor)
    predictor = MultiPrecisionPredictor(tmp_path, None)
    threads = [threading.Thread(target=predictor.resolve, args=("laya-v2.2-fp8",))
               for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert len(FakePredictor.created) == 1


def test_multi_precision_evicts_least_recent(tmp_path, monkeypatch):
    _variant(tmp_path, "laya-v2.2-fp8", "fp8")
    _variant(tmp_path, "laya-v2.2-int4", "int4")
    FakePredictor.created.clear()
    monkeypatch.setattr(ad_classifier, "AdClassifierPredictor", FakePredictor)
    monkeypatch.setenv("LAYA_MAX_RESIDENT_MODELS", "1")
    predictor = MultiPrecisionPredictor(tmp_path, None)
    predictor.resolve("laya-v2.2-fp8")
    predictor.resolve("laya-v2.2-int4")
    predictor.resolve("laya-v2.2-fp8")
    assert len(FakePredictor.created) == 3


def test_fp32_precision_loads_fp32_weights(tmp_path, tiny_model_dir):
    directory = tmp_path / "fp32-variant"
    directory.mkdir()
    for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
        if (tiny_model_dir / name).exists():
            shutil.copy2(tiny_model_dir / name, directory / name)
    (directory / "PRECISION.txt").write_text("fp32", encoding="utf-8")
    predictor = AdClassifierPredictor(directory, None)
    assert next(predictor.model.parameters()).dtype == torch.float32
