from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from server.jev import MODEL_ID, JevRequest, LayaPrompt, _text
from server.jev_role_head import RoleHead
from server.jev_roles import AD_REFERENCE, CLEAN_REFERENCE, DEFAULT, LINKED, MESSAGE, PROFILE, STICKER, token_roles
from server.jev_scan import EVIDENCE, ScanRuntime, question_digest, speaker_scope


@pytest.fixture
def head():
    model = RoleHead().eval()
    model.anchors.copy_(torch.arange(18).view(-1, 1))
    return model


def test_question_groups_check_type_order_and_instruction(head):
    types = pytest.importorskip('laya.common').QTYPES
    heads = [dict(qtype=types[kind]) for kind in ('choice', 'score', 'choice', 'choice', 'score')]
    queries = head.anchors[[17, 16, 10, 11, 9, 8, 12, 13, 14, 15, 15, 14, 13, 12]].clone()
    counts = [2, 2, 2, 4, 4]
    groups = [(10, [1, 0]), (8, [5, 4]), (12, [13, 12, 11, 10])]
    assert head.match(queries, heads, counts) == groups
    queries[0] += 0.25
    assert head.match(queries, heads, counts) == groups[1:]


def test_mixed_questions_keep_full_context_for_unrelated_queries(head):
    types = pytest.importorskip('laya.common').QTYPES
    runtime = ScanRuntime.__new__(ScanRuntime)
    runtime._lock, runtime._device, runtime.architecture = Lock(), torch.device('cpu'), EVIDENCE
    model = Mock(roles=head, words=torch.ones(8, 256), shapes=torch.ones(128, 128))
    model.questions.return_value = head.anchors[[8, 9, 5, 6]]
    model.side_effect = lambda ids, *args, **kwargs: torch.tensor([[float(ids.size(1)), 0.] * 2])
    runtime.model = model
    pair = dict(qtype=types['choice'], input_ids=[1, 2, 3, 4, 3, 5, 2], markers=[2, 4])
    prompt = LayaPrompt([1, 2, 3], [pair, pair], [2, 2], 2, 16, ('a', 'b'),
                        roles=[MESSAGE, AD_REFERENCE, DEFAULT])
    output = runtime.score(prompt)
    torch.testing.assert_close(torch.tensor(output), torch.tensor([[2., 0.], [3., 0.]]).softmax(-1))
    assert prompt.state == [1, 2, 3]


def test_references_are_bounded_and_not_direct_evidence(head):
    roles = [MESSAGE, PROFILE, AD_REFERENCE, CLEAN_REFERENCE, DEFAULT]
    words = torch.ones(5, 256)
    words[3] *= -1
    ids, glyphs = torch.arange(5)[None], torch.randn(5, 128)
    prompt = SimpleNamespace(roles=roles)
    groups = [(10, [0, 1])]
    routed, features, _, correction = head.route(ids, glyphs, words, prompt, groups, None)
    assert correction[-1].item() == pytest.approx(0.04)
    assert routed.tolist() == [[0, 1, 4]] and torch.equal(features, glyphs[[0, 1, 4]])
    assert head.route(ids, glyphs, words, prompt, [], None)[0] is ids
    assert head.route(ids, glyphs, words, prompt, groups * 2, None)[-1] is None
    scope = torch.tensor([[True, False, True, True, True]]), torch.tensor([True, True])
    _, _, filtered, correction = head.route(ids, glyphs, words, prompt, groups, scope)
    assert correction is None and filtered[0].tolist() == [[True, False, True]]
    prompt.roles[-1] = MESSAGE
    with pytest.raises(ValueError, match='separator'):
        head.route(ids, glyphs, words, prompt, groups, None)


@pytest.mark.parametrize('size', [1024, 1025])
def test_length_gate_counts_evidence_not_references(head, size):
    prompt = SimpleNamespace(roles=[MESSAGE] + [DEFAULT] * (size - 1) + [AD_REFERENCE] * 32 + [DEFAULT])
    ids = torch.zeros(1, len(prompt.roles), dtype=torch.long)
    direct, _, _, correction = head.route(ids, torch.zeros(ids.numel(), 128), torch.ones(1, 256),
                                          prompt, [(10, [0, 1])], None)
    assert direct.size(1) == size + 1 and (correction is None) == (size > 1024)


@pytest.mark.parametrize('body,profile', [(5., -6.), (-6., 5.)])
def test_technical_subject_cannot_override_direct_offer(body, profile):
    mapping = {0: list(range(8)), 8: [8, 9], 10: [11, 10], 12: [12, 13, 14, 15]}
    logits = torch.zeros(18)
    logits[[5, 8, 11, 14]] = 8
    topic = torch.tensor(4.)
    offer = RoleHead.adjust(logits, mapping, torch.tensor(body), torch.tensor(profile), topic, -0.04)
    assert offer[10:12].softmax(0)[1] > 0.95
    clean = RoleHead.adjust(logits, mapping, torch.tensor(-6.), torch.tensor(-4.), topic, 0.04)
    assert clean[10:12].softmax(0)[1] < 0.1
    assert clean[:8].argmax() == 2 and clean[8] < clean[9] and clean[12:16].argmax() == 0
    assert torch.equal(clean[16:], logits[16:])
    unrelated = RoleHead.adjust(logits, mapping, torch.tensor(-6.), torch.tensor(-4.), -topic * 3, 0.)
    assert unrelated[10:12].softmax(0)[1] > 0.95


@pytest.mark.parametrize('technical', [False, True])
def test_contact_head_does_not_change_ordinary_predictions(head, technical):
    candidate = RoleHead(contacts=True, technical=technical).eval()
    missing = candidate.load_state_dict(head.state_dict(), strict=False).missing_keys
    assert len(missing) == 10 and all(key.startswith('contact.') for key in missing)
    candidate.contact.forward = Mock(side_effect=AssertionError('unexpected contact routing'))
    inputs = (torch.arange(3)[None], torch.randn(3, 128), torch.randn(3, 256),
              SimpleNamespace(roles=[MESSAGE, PROFILE, DEFAULT]), [(10, [0, 1])], None)
    torch.testing.assert_close(candidate.route(*inputs), head.route(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize('prior,profile,body,topic,baseline,expected', [
    (-6., 6., -5., 4., -9., False), (6., -6., -5., 4., 9., True),
    (6., -6., 5., -9., -9., True), (-6., -6., -5., 4., 9., False),
    (6., 6., -5., -9., -9., True), (-6., 6., 0.1, 4., -9., None),
])
def test_linked_discussion_defers_on_conflict_but_keeps_direct_offers(prior, profile, body, topic, baseline, expected):
    model = RoleHead(contacts=True, technical=True).eval()
    model.forward = Mock(return_value=torch.tensor([[-5., 0., topic], [0., prior, -9.]]))
    model.contact.forward = Mock(return_value=torch.tensor([[body, 0., topic], [0., profile, -9.]]))
    inputs = (torch.arange(3)[None], torch.randn(3, 128), torch.randn(3, 256),
              SimpleNamespace(roles=[MESSAGE, LINKED, DEFAULT]), [(10, [0, 1])], None)
    correction = model.route(*inputs)[-1]
    logits = torch.tensor([baseline, 0.])
    assert (correction is None) == (prior * profile < 0 and body <= 0)
    adjusted = logits if correction is None else model.adjust(logits, *correction)
    probability = adjusted.softmax(0)[0]
    if expected is None:
        assert probability < .85
    else:
        assert probability > .95 if expected else probability < .15


@pytest.mark.parametrize('role,prior,profile,body,expected', [
    (MESSAGE, -6., -6., -6., True), (STICKER, -6., -6., -6., False),
    (STICKER, 6., -6., -6., True), (STICKER, -6., -6., 6., True),
])
def test_technical_head_preserves_ordinary_offers_and_requires_sticker_agreement(role, prior, profile, body, expected):
    model = RoleHead(contacts=True, technical=True).eval()
    model.forward = Mock(return_value=torch.tensor([[6., 0., -9.], [0., prior, -9.]]))
    model.contact.forward = Mock(return_value=torch.tensor([[body, 0., -9.], [0., profile, -9.]]))
    inputs = (torch.arange(3)[None], torch.randn(3, 128), torch.randn(3, 256),
              SimpleNamespace(roles=[role, LINKED, DEFAULT]), [(10, [0, 1])], None)
    logits = torch.tensor([-9. if role == MESSAGE else 9., 0.])
    probability = model.adjust(logits, *model.route(*inputs)[-1]).softmax(0)[0]
    assert probability > .95 if expected else probability < .15


@pytest.mark.parametrize('message,prior_profile,profile,baseline,expected', [
    (-8., -6., -6., 9., False), (6., -6., -6., -9., True), (-8., 5., 6., -9., True),
    (-8., -6., 6., -9., False), (-8., -6., 6., 9., True),
])
def test_sticker_contacts_require_evidence_not_just_low_severity(message, prior_profile, profile, baseline, expected):
    model = RoleHead(contacts=True).eval()
    model.forward = Mock(return_value=torch.tensor([[1., 0., -9.], [0., prior_profile, -9.]]))
    model.contact.forward = Mock(return_value=torch.tensor([[message, 0., -9.], [0., profile, -9.]]))
    groups = [(0, list(range(8))), (8, [8, 9]), (10, [10, 11]), (12, [12, 13, 14, 15])]
    inputs = (torch.arange(3)[None], torch.randn(3, 128), torch.randn(3, 256),
              SimpleNamespace(roles=[STICKER, LINKED, DEFAULT]), groups, None)
    logits = torch.zeros(16)
    logits[5], logits[8], logits[10], logits[12] = 6, 6, baseline, 8
    adjusted = model.adjust(logits, *model.route(*inputs)[-1])
    probability = adjusted[10:12].softmax(0)[0]
    assert probability > .95 if expected else probability < .15


@pytest.mark.parametrize('user,masked', [({'user': '2'}, True), ({'user_id': 2}, True),
                                         ({'user': '@another'}, True), ({'user': '@EXAMPLE'}, False),
                                         ({'user_id': 1, 'username': 'another'}, False), ({}, False)])
def test_long_history_uses_consistent_author_identity(user, masked):
    state = dict(sender=dict(user_id=1, username='example'), message=dict(text='当前'),
                 recent_context=[dict(user, text='历史' * 700)], known_ad_patterns='参考' * 900)
    request = JevRequest(model=MODEL_ID, state=state, questions={
        'question': dict(type='choice', instructions='当前发言', criteria=dict(ad='推广', clean='交流'))})
    text = _text(state)
    offsets = [(index, index + 1) for index in range(len(text))]
    result = speaker_scope(request, offsets, [2], signature=question_digest(request.questions['question']),
                           roles=token_roles(state, text, offsets))
    assert (result is not None) == masked
    if masked:
        direct, _ = result
        assert direct[text.index('当前')] and not direct[text.index('历史')]


@pytest.mark.parametrize('tag', ['ocr', 'other_quote'])
def test_unclosed_markup_cannot_hide_active_solicitation(tag):
    state = {'message': {'text': f'更新<{tag}>示例，联系我购买'}}
    text = _text(state)
    start = text.index('联系我购买')
    assert token_roles(state, text, [(start, start + 5)]) == [MESSAGE, DEFAULT]
