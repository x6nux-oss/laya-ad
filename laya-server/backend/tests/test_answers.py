"""题目回答语义：kind 不能被 p_ad 归一化放大约束，severity 等级不能依赖标签顺序。"""
import threading

import pytest
from pydantic import ValidationError

from server.ad_classifier import _MicroBatcher, _kind_answer, _severity_answer
from server.schemas import InferenceRequest

KIND_INDEX = {"promo": 0, "scam": 1}
KIND_PROBS = [0.8, 0.2]

SEV = ["harmless", "mild promotion", "clear traffic-driving",
       "scam, explicit porn or mass flooding"]
SEV_INDEX = {label: i for i, label in enumerate(SEV)}


def test_kind_question_normal_without_none_is_unsupported():
    # 正常消息 + 不含 none 的 7 类请求：不能返回高置信广告类型
    assert _kind_answer(["promo", "scam"], 0.02, 0.98, KIND_PROBS, KIND_INDEX) is None


def test_kind_question_ad_returns_normalized_probabilities():
    ans = _kind_answer(["promo", "scam"], 0.6, 0.4, KIND_PROBS, KIND_INDEX)
    assert ans["choice"] == "promo"
    assert ans["confidence"] == pytest.approx(0.8)
    assert ans["unsupported"] is False


def test_kind_question_normal_with_none_returns_none_label():
    ans = _kind_answer(["none", "promo", "scam"], 0.02, 0.98, KIND_PROBS, KIND_INDEX)
    assert ans["choice"] == "none"
    assert ans["confidence"] == pytest.approx(0.98)


def test_severity_score_is_label_order_independent():
    probs = [0.1, 0.2, 0.3, 0.4]
    normal = _severity_answer(SEV, 0.9, 0.1, probs, SEV_INDEX)
    reversed_ = _severity_answer(list(reversed(SEV)), 0.9, 0.1, probs, SEV_INDEX)
    assert normal["score"] == pytest.approx(2.0)
    assert reversed_["score"] == pytest.approx(2.0)


def test_severity_non_ad_mass_on_level_zero_regardless_of_order():
    reversed_ = list(reversed(SEV))
    ans = _severity_answer(reversed_, 0.01, 0.99, [0.1, 0.2, 0.3, 0.4], SEV_INDEX)
    assert ans["score"] == 0
    assert ans["probabilities"][str(reversed_.index("harmless"))] == 1.0


def test_severity_unknown_labels_are_unsupported():
    assert _severity_answer(["a", "b", "c", "d"], 0.9, 0.1, [0.25] * 4, SEV_INDEX) is None


def test_max_len_can_truncate_below_512():
    questions = {"q": {"type": "noul", "instructions": "is this an ad?"}}
    assert InferenceRequest(state="x", questions=questions, max_len=256).max_len == 256
    with pytest.raises(ValidationError):
        InferenceRequest(state="x", questions=questions, max_len=8192)


def test_microbatch_submit_times_out_when_forward_hangs():
    release = threading.Event()

    def forward(texts, seq_len):
        release.wait(5)
        return [(0.0, 1.0, None, None, None) for _ in texts]

    batcher = _MicroBatcher(forward, max_batch=1, window_ms=0)
    try:
        with pytest.raises(TimeoutError):
            batcher.submit("x", 8, timeout_s=0.05)
    finally:
        release.set()
