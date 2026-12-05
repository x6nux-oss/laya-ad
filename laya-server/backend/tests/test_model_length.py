import json
from types import SimpleNamespace

from server.ad_classifier import AdClassifierPredictor


def test_model_training_length_caps_explicit_and_default_requests(monkeypatch, tmp_path):
    captured = []
    (tmp_path / "dual_config.json").write_text(json.dumps({"max_len": 128}), encoding="utf-8")
    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "ad", 1: "normal"}))
    monkeypatch.setattr("server.ad_classifier.torch.set_num_threads", lambda count: None)
    monkeypatch.setattr("server.ad_classifier.detect_precision", lambda path: "fp32")
    tokenizer = lambda *args, **kwargs: {"input_ids": [1]}
    monkeypatch.setattr("server.ad_classifier.load_ad_model", lambda *args, **kwargs: (model, tokenizer))
    monkeypatch.setattr("server.ad_classifier._MicroBatcher", lambda *args: SimpleNamespace(
        submit=lambda text, seq_len: captured.append(seq_len) or (0.7, 0.3, None, None, None)))
    predictor = AdClassifierPredictor(tmp_path, "cpu")
    predictor.predict("text", {}, max_len=512)
    predictor.predict("text", {})
    predictor.predict("text", {}, max_len=64)
    assert captured == [128, 128, 64]
