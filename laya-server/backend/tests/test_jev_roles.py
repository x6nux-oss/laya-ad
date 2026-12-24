import re
from unittest.mock import Mock

import pytest

from server.jev import MODEL_ID, JevRequest, LayaTokenizer, TokenLimit, _text, compile_request
from server.jev_roles import (AD_REFERENCE, CLEAN_REFERENCE, DEFAULT, HISTORY, LINKED, MESSAGE, OCR, OTHER,
                              PROFILE, QUOTE, STICKER, token_roles)


def char_roles(state, *, contacts=False):
    text = _text(state)
    roles = token_roles(state, text, [(index, index + 1) for index in range(len(text))], contacts=contacts)
    assert len(roles) == len(text) + 1 and roles[-1] == DEFAULT
    return text, roles


def check_spans(state, spans, *, contacts=False):
    text, roles = char_roles(state, contacts=contacts)
    for needle, role in spans.items():
        start = text.index(needle)
        assert roles[start:start + len(needle)] == [role] * len(needle), needle


def test_contact_model_sees_sticker_ocr_not_quoted_or_historical_offers():
    state = {'message': {'text': ' <sticker id=5>😄<ocr>限时出售</ocr><other_quote>转述</other_quote></sticker>私聊下单'},
             'sender': {'username': 'example', 'bio': '联络', 'bio_links': [{'title': '转信', 'about': '机器人简介'}]},
             'recent_context': [{'user': '@another', 'text': '<sticker><ocr>旧广告</ocr></sticker>'}],
             'known_ad_patterns': [{'sticker': '样例'}]}
    check_spans(state, {'限时出售': OCR, '转信': PROFILE, '机器人简介': PROFILE, '私聊下单': MESSAGE})
    check_spans(state, {'限时出售': STICKER, '转述': QUOTE, '私聊下单': STICKER, '旧广告': OTHER,
                        '转信': LINKED, '机器人简介': LINKED, '联络': PROFILE, '样例': AD_REFERENCE}, contacts=True)
    assert STICKER not in char_roles(dict(state, join_check=True), contacts=True)[1]
    plain = {'message': {'text': '仅截图<ocr>广告词</ocr>'}, 'sender': {'bio_links': [{'about': ' '}]}}
    assert char_roles(plain, contacts=True) == char_roles(plain)


@pytest.mark.parametrize('body', ['<sticker id="1">👍<ocr>推广</ocr></sticker>',
                                  '&lt;sticker&gt;👍&lt;ocr&gt;推广&lt;/ocr&gt;&lt;/sticker&gt;',
                                  '<![CDATA[<sticker>👍<ocr>推广</ocr></sticker>]]>'])
def test_contact_xml_keeps_sticker_content_and_linked_titles(body):
    state = (f'<state><message><text>{body}</text></message><sender><bio>普通</bio>'
             '<bio_links><item><title>付费购买</title></item></bio_links></sender></state>')
    check_spans(state, {'推广': STICKER, '普通': PROFILE, '付费购买': LINKED}, contacts=True)


@pytest.mark.parametrize('reverse', [False, True])
def test_exact_json_offsets_do_not_match_keys_or_duplicate_content(reverse):
    repeated = '🍋同文"\\\nEnglish\t\x00'
    state = {'"\n前缀': [False, None, 4.5, {}, [], '🍃'], 'message': {'text': repeated},
             'known_false_positives': [{'known_ad_patterns': repeated}], 'sender': {'bio': repeated},
             'fake': {'known_ad_patterns': repeated}, 'known_ad_patterns': {'nested': [repeated]},
             'recent_context': [{'user': 'unknown', 'text': repeated}]}
    expected = [MESSAGE, CLEAN_REFERENCE, PROFILE, DEFAULT, AD_REFERENCE, HISTORY]
    if reverse:
        state = dict(reversed(state.items()))
        expected.reverse()
    text, roles = char_roles(state)
    literal = _text([repeated])[2:-2]
    matches = list(re.finditer(re.escape(literal), text))
    for match, role in zip(matches, expected, strict=True):
        assert roles[match.start():match.end()] == [role] * len(literal)
        edge = role if role in (AD_REFERENCE, CLEAN_REFERENCE) else DEFAULT
        assert roles[match.start() - 1] == roles[match.end()] == edge
    check_spans(state, {'nested': AD_REFERENCE, '"known_false_positives":': DEFAULT, '"message":': DEFAULT})
    key_roles = [CLEAN_REFERENCE, DEFAULT, DEFAULT]
    if reverse:
        key_roles.reverse()
    for key, expected_role in zip(re.finditer('"known_ad_patterns":', text), key_roles, strict=True):
        assert set(roles[key.start():key.end()]) == {expected_role}


@pytest.mark.parametrize('key', ['join_check', 'prewarm_check'])
def test_only_explicit_profile_checks_exclude_the_synthetic_greeting(key):
    state = {'message': {'text': '你好<ocr>识别内容</ocr>'}, 'known_ad_patterns': '示例',
             'sender': {'bio': '简介', key: True}, 'known_false_positives': '反例'}
    check_spans(state, {'你好': MESSAGE})
    check_spans({**state, key: False}, {'你好': MESSAGE})
    check_spans({**state, key: True}, {'你好': DEFAULT, '识别内容': OCR, '示例': AD_REFERENCE,
                                       '反例': CLEAN_REFERENCE, '简介': PROFILE})


def test_history_owner_profile_and_inline_markup_are_separate():
    state = {'recent_context': [{'user': '001', 'text': '旧消息<ocr>未闭合'},
                                {'user': '@EXAMPLE', 'text': '本人<other_quote>转述</other_quote>尾部'},
                                {'user': '@another', 'text': '他人<ocr>他图</ocr>'},
                                {'user': 'unverified', 'text': '昵称未知'}, {'text': '没有身份'},
                                {'user': 0, 'text': '非法编号'}, {'user_id': 1, 'username': 'another', 'text': '冲突'}],
             'review_history': [{'user_id': '2', 'message': {'text': '不同作者'}}, {'body': '待审文字'}],
             'sender': {'user_id': 1, 'username': 'Example', 'first_name': '昵称本人', 'bio': '个人简介',
                        'bio_links': [{'title': '频道名字', 'about': '频道说明'}], 'profile_ok': '真值'},
             'message': {'text': '当前<other_quote id="3">引言<OCR>图内</OCR>后文</other_quote>结束'},
             'known_ad_patterns': '<ocr>广告示例</ocr>', 'known_false_positives': '<other_quote>误报示例</other_quote>'}
    check_spans(state, {'旧消息': HISTORY, '未闭合': OCR, '本人<': HISTORY, '转述': QUOTE, '尾部': HISTORY,
                        '他人': OTHER, '他图': OTHER, '昵称未知': HISTORY, '没有身份': HISTORY, '非法编号': HISTORY,
                        '冲突': HISTORY, '不同作者': OTHER, '待审文字': HISTORY, 'Example': PROFILE,
                        '昵称本人': PROFILE, '个人简介': PROFILE, '频道名字': PROFILE, '频道说明': PROFILE,
                        '真值': DEFAULT, '当前': MESSAGE, '引言': QUOTE, '图内': OCR, '后文': QUOTE, '结束': MESSAGE,
                        '广告示例': AD_REFERENCE, '误报示例': CLEAN_REFERENCE})


@pytest.mark.parametrize('empty', ['', ' \n', None, [], {}])
def test_empty_references_and_overlapping_token_boundaries_are_conservative(empty):
    state = {'known_false_positives': empty, 'known_ad_patterns': '示例',
             'message': {'text': '正文写了 "known_false_positives": "假字段"'}}
    text, roles = char_roles(state)
    assert CLEAN_REFERENCE not in roles
    start, end = text.index('示例'), text.index('正文')
    offsets = [(start, start + 2), (start, start + 1), (start - 1, start + 1), (start, end + 2),
               (end, end + 2), (end, end), (-1, 1), (0, len(text) + 1)]
    assert token_roles(state, text, offsets) == [AD_REFERENCE, AD_REFERENCE, AD_REFERENCE, AD_REFERENCE, MESSAGE,
                                                 DEFAULT, DEFAULT, DEFAULT, DEFAULT]
    assert roles[start - 1] == roles[start + 2] == DEFAULT
    assert roles[text.index('假字段')] == MESSAGE


def test_xml_direct_children_raw_offsets_cdata_and_late_sender():
    state = ('<?xml version="1.0"?><state>🍃前缀\r\n<!--注释--><known_ad_patterns hint="a>b">'
             '<item>广告&amp;样例</item><ocr>内嵌广告</ocr></known_ad_patterns>'
             '<known_false_positives><![CDATA[<ocr>误报样例</ocr>]]></known_false_positives>'
             '<recent_context><item user="@Other"><text>明确他人</text></item>'
             '<item><text>本人历史</text><user>7</user></item><item><text>未知作者</text></item></recent_context>'
             '<message><text>😃当前&#13;正文<other_quote>引用<ocr>截图</ocr></other_quote>收尾'
             '&lt;ocr&gt;转义截图&lt;/ocr&gt;<![CDATA[普通文字]]></text></message>'
             '<sender><user_id>7</user_id><username>Example</username><bio>简介</bio></sender>'
             '<nested><known_ad_patterns>伪字段</known_ad_patterns></nested></state>')
    check_spans(state, {'🍃前缀': DEFAULT, '注释': DEFAULT, 'hint': AD_REFERENCE, 'known_ad_patterns': DEFAULT,
                        '广告&amp;样例': AD_REFERENCE, '内嵌广告': AD_REFERENCE, '<ocr>误报样例</ocr>': CLEAN_REFERENCE,
                        '明确他人': OTHER, '本人历史': HISTORY, '未知作者': HISTORY, '😃当前&#13;正文': MESSAGE,
                        '引用': QUOTE, '截图': OCR, '收尾': MESSAGE, '转义截图': OCR, '普通文字': MESSAGE,
                        'Example': PROFILE, '简介': PROFILE, '伪字段': DEFAULT})


def test_nested_reference_keys_xml_attributes_and_cross_border_tokens_stay_in_reference():
    state = {'known_ad_patterns': {'contact @inside': [{'info': '内容'}]},
             'known_false_positives': ['正常'], 'message': {'text': '本次实际内容'}}
    check_spans(state, {'"known_ad_patterns":': DEFAULT, _text(state['known_ad_patterns']): AD_REFERENCE,
                        '"known_false_positives":': DEFAULT, '["正常"]': CLEAN_REFERENCE,
                        '"message":{"text":"': DEFAULT, '本次实际内容': MESSAGE})
    xml = ('<root><known_ad_patterns><promo title="广告属性">内容</promo></known_ad_patterns>'
           '<known_false_positives sample="正常示例"/><message>本次实际内容</message></root>')
    check_spans(xml, {'<known_ad_patterns>': DEFAULT, '<promo title="广告属性">内容</promo>': AD_REFERENCE,
                      '正常示例': CLEAN_REFERENCE, '<message>': DEFAULT, '本次实际内容': MESSAGE})
    stop = xml.index('</known_ad_patterns>')
    assert token_roles(xml, xml, [(stop - 1, stop + 1), (stop, stop + 1)]) == [AD_REFERENCE, DEFAULT, DEFAULT]


@pytest.mark.parametrize('state', [
    '提及 known_ad_patterns 和 <known_false_positives>假标签</known_false_positives>',
    '{"known_ad_patterns":"只是字符串"}', [{'known_false_positives': '不是顶层对象'}],
    '<state><known_ad_patterns>未闭合</state>', '<chat><message>部分有效</message></chat><extra/>',
    '<message><known_ad_patterns>嵌套假字段</known_ad_patterns></message>',
    '<!DOCTYPE state [<!ENTITY custom "expanded">]><state><message>&custom;</message></state>',
    '<!DOCTYPE state SYSTEM "file:///not-a-resource"><state><message>不要读取</message></state>',
    '<state><message>非法实体&bogus;</message></state>',
    '<state><message>超深</message>' + '<a>' * 64 + '</a>' * 64 + '</state>',
])
def test_untrusted_or_unsupported_state_is_untouched(state):
    assert set(char_roles(state)[1]) == {DEFAULT}


class OffsetTokenizer:
    cls_token_id, sep_token_id, mask_token_id, pad_token_id = 1, 2, 3, 0
    calls = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        self.calls += 1
        assert kwargs == {'add_special_tokens': False, 'return_offsets_mapping': True}
        return {'input_ids': self.encode(text), 'offset_mapping': [(index, index + 1) for index in range(len(text))]}


def test_mapper_is_opt_in_and_reuses_full_state_without_changing_dynamic_questions():
    pytest.importorskip('laya.common')
    state = {'message': {'text': ''}, 'known_ad_patterns': '示例'}
    state['message']['text'] = '长' * (8192 - len(_text(state)))
    request = JevRequest(model=MODEL_ID, state=state, questions={
        'custom': {'type': 'choice', 'instructions': 'Any message?', 'criteria': {'other': '其他', 'yes': '有'}},
        'level': {'type': 'score', 'instructions': '级别', 'criteria': ['正常', '异常']},
        'binary': {'type': 'noul'}, 'fallback': {'type': 'choice', 'criteria': {'ad': '推广', 'clean': '交流'}}})
    base = OffsetTokenizer()
    tokenizer = LayaTokenizer(base, glyphs=True)
    tokenizer.evidence_scope = Mock(return_value=([True] * 8193, [False] * 8))
    original = compile_request(request, tokenizer)
    assert original.roles is None and base.calls == 1
    assert len(tokenizer.evidence_scope.call_args.args) == 3 and not tokenizer.evidence_scope.call_args.kwargs
    tokenizer.role_mapper = Mock(wraps=token_roles)
    prompt = compile_request(request, tokenizer)
    assert base.calls == 2 and tokenizer.role_mapper.call_count == 1
    assert tokenizer.role_mapper.call_args.args[2] is tokenizer.evidence_scope.call_args.args[1]
    assert tokenizer.evidence_scope.call_args.kwargs['roles'] is prompt.roles
    assert prompt.state == original.state and prompt.glyphs == original.glyphs
    assert prompt.heads == original.heads and prompt.option_counts == original.option_counts
    assert prompt.roles == char_roles(state)[1] and len(prompt.roles) == len(prompt.state) == 8193
    ordinary = LayaTokenizer(base)
    ordinary.role_mapper = tokenizer.role_mapper
    assert compile_request(request, ordinary).roles is None
    with pytest.raises(TokenLimit):
        compile_request(request.model_copy(update={'state': '多' * 8193}), tokenizer)
    assert tokenizer.role_mapper.call_count == 1
