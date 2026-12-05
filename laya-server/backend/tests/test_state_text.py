"""state → 文本序列化：必须与训练语料同分布。

训练语料（data/processed_4h/train.jsonl）只出现两种结构标记：
- ［入群资料检查］（发送者资料，位于文本开头）
- ［引用］（正文内）
服务端曾使用 ［消息］/［发送者］ 等训练中不存在的标记，实测把正常消息假阳率从 4% 拉到 46%。
"""
from server.ad_classifier import _AD_RE, _extract_text

SENDER = {
    "first_name": "小明",
    "last_name": "王",
    "username": "xm123",
    "bio": "卖茶",
    "age_hours": 3,
    "msgs_in_group": 2,
    "prior_ad_hits": 1,
}

UNTRAINED = (
    "［消息］", "［发送者］", "入群时长(h)", "群内发言数", "历史广告命中",
    "［资料链接］", "［命中规则］", "［近期消息］", "［消息特征］",
    "［已知广告模式］", "［已知误报］", "［群］",
)


def test_message_only_is_verbatim():
    assert _extract_text({"message": {"text": "今晚排练改到七点半"}}) == "今晚排练改到七点半"


def test_sender_uses_training_join_check_format():
    text = _extract_text({"message": {"text": "加微信领福利"}, "sender": SENDER})
    assert text.startswith("［入群资料检查］\n")
    assert "昵称/用户名: 小明 王 (@xm123)" in text
    assert "简介: 卖茶" in text
    assert "类型: none" in text
    assert text.endswith("\n加微信领福利")
    for marker in UNTRAINED:
        assert marker not in text


def test_sender_without_username_matches_training_shape():
    text = _extract_text({"sender": {"first_name": "•"}})
    assert text == "［入群资料检查］\n昵称/用户名: •\n类型: none"


def test_sender_and_message_order_profile_first():
    text = _extract_text({"sender": {"first_name": "A"}, "message": {"text": "正文"}})
    assert text.index("［入群资料检查］") < text.index("正文")


def test_ad_regex_does_not_match_word_substrings():
    assert _AD_RE.search("Is the sender an admin?") is None
    assert _AD_RE.search("Please read this") is None
    assert _AD_RE.search("a bad message") is None
    assert _AD_RE.search("Is this an ad?") is not None
    assert _AD_RE.search("这是广告吗") is not None
