import time
from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client_factory():
    with ExitStack() as stack:
        yield lambda *args, **kwargs: stack.enter_context(TestClient(*args, **kwargs))


def wait_for_usage(client, requests):
    deadline = time.monotonic() + 5
    while True:
        usage = client.get('/internal/usage').json()
        if usage['totals']['requests'] == requests:
            return usage
        assert time.monotonic() < deadline, usage
        time.sleep(0.01)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """微型 ModernBERT（2 层 × 32 hidden）+ 真实 tokenizer，落成 fp32 safetensors 目录。"""
    import torch  # noqa: F401
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              ModernBertConfig)

    d = tmp_path_factory.mktemp("tiny-model")
    tok = AutoTokenizer.from_pretrained("bert-base-cased")
    tok.save_pretrained(d)
    cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2,
                           max_position_embeddings=128,
                           pad_token_id=tok.pad_token_id or 0,
                           bos_token_id=tok.cls_token_id or 0,
                           eos_token_id=tok.sep_token_id or 0,
                           cls_token_id=tok.cls_token_id or 0,
                           mask_token_id=None)
    model = AutoModelForSequenceClassification.from_config(cfg)
    model.config.id2label = {0: "ad", 1: "normal"}
    model.config.label2id = {"ad": 0, "normal": 1}
    model.save_pretrained(d, safe_serialization=True)
    (d / "PRECISION.txt").write_text("fp8", encoding="utf-8")
    (d / "MODEL_ID.txt").write_text("laya-test-fp8", encoding="utf-8")
    return d
