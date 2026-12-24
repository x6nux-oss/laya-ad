"""Map existing Jev state token offsets to the source of each piece of evidence."""

import re
from json.encoder import encode_basestring
from xml.parsers import expat

from .jev import _text


DEFAULT, MESSAGE, PROFILE, HISTORY, OTHER, QUOTE, OCR, STICKER, LINKED, AD_REFERENCE, CLEAN_REFERENCE = range(11)
_REFERENCE = {'known_ad_patterns': AD_REFERENCE, 'known_false_positives': CLEAN_REFERENCE}
_HISTORY = {'recent_context', 'review_history'}
_AUTHOR_FIELDS = {'user', 'user_id', 'username'}
_PROFILE = {'username', 'first_name', 'last_name', 'name', 'nickname', 'display_name', 'bio',
            'bio_links', 'links', 'handle', 'about', 'description'}
_MARKUP = re.compile(r'(?:<|&lt;)(/?)(other_quote|ocr)(?:\s[^<>&]*)?(?:>|&gt;)', re.IGNORECASE)
_STICKER = re.compile(r'(?:<|&lt;)sticker(?:\s[^<>&]*)?(?:>|&gt;)', re.IGNORECASE)
_INLINE = {'ocr': OCR, 'other_quote': QUOTE}


def _identity(record):
    if not isinstance(record, dict):
        return None, None
    user = record.get('user')
    user = str(user).strip() if isinstance(user, (str, int)) else ''
    number = record.get('user_id', user)
    number = str(number).strip() if isinstance(number, (str, int)) else ''
    user_id = (int(number) or None) if re.fullmatch(r'-?[0-9]{1,20}', number) else None
    name = record.get('username')
    if not isinstance(name, str) or not name.strip():
        name = user if user.startswith('@') else ''
    name = name.strip().removeprefix('@') if isinstance(name, str) else ''
    return user_id, name.lower() if re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{2,31}', name) else None


def _history_role(author, entry):
    matches = [current == previous for current, previous in zip(author, _identity(entry))
               if current is not None and previous is not None]
    return OTHER if matches and not any(matches) else HISTORY


def _role(path, history):
    if not path:
        return DEFAULT
    root = path[0]
    if root in _REFERENCE:
        return _REFERENCE[root]
    if path in (('message',), ('message', 'text')):
        return MESSAGE
    if path[:2] == ('sender', 'bio_links'):
        return LINKED
    if root == 'sender' and len(path) > 1 and path[1] in _PROFILE:
        return PROFILE
    if root in _HISTORY and (len(path) == 1 or path[-1] in ('message', 'text', 'body', 'content', 'caption')):
        return history
    return DEFAULT


def _mark(marks, start, text, role, contacts):
    if not role or not text.strip():
        return
    if contacts and role == MESSAGE and _STICKER.match(text.lstrip()):
        role = STICKER
    marks[start:start + len(text)] = bytes([role]) * len(text)
    if role not in (MESSAGE, STICKER, HISTORY) or ('<' not in text and '&lt;' not in text):
        return
    stack = []
    cursor = opened = 0
    for tag in _MARKUP.finditer(text):
        if stack and not (role == STICKER and stack == [OCR]):
            marks[start + cursor:start + tag.start()] = bytes([stack[-1]]) * (tag.start() - cursor)
        source = _INLINE[tag[2].lower()]
        if not tag[1] and not tag[0].endswith(('/>', '/&gt;')):
            if not stack:
                opened = tag.end()
            stack.append(source)
        elif tag[1] and stack and stack[-1] == source:
            stack.pop()
        cursor = tag.end()
    if stack and role in (MESSAGE, STICKER):
        marks[start + opened:start + len(text)] = bytes([role]) * (len(text) - opened)
    elif stack:
        marks[start + cursor:start + len(text)] = bytes([stack[-1]]) * (len(text) - cursor)


def _json_roles(state, marks, contacts):
    author = _identity(state.get('sender'))

    def visit(value, path, start, history=HISTORY):
        if isinstance(value, str):
            encoded = encode_basestring(value)
            if value.strip():
                _mark(marks, start + 1, encoded[1:-1], _role(path, history), contacts)
            return start + len(encoded)
        if path and path[0] in _REFERENCE:
            literal = _text(value)
            if value is not None and value not in ([], {}):
                _mark(marks, start, literal, _REFERENCE[path[0]], contacts)
            return start + len(literal)
        if not isinstance(value, (dict, list)):
            return start + len(_text(value))
        cursor = start + 1
        if isinstance(value, dict):
            if path and path[0] in _HISTORY and not _AUTHOR_FIELDS.isdisjoint(value):
                history = _history_role(author, value)
            for key, child in value.items():
                cursor += len(encode_basestring(key)) + 1
                cursor = visit(child, (*path, key), cursor, history) + 1
        else:
            for child in value:
                cursor = visit(child, path, cursor, history) + 1
        return cursor if value else cursor + 1

    visit(state, (), 0)


def _xml_roles(text, marks, contacts):
    raw = text.encode('utf-8')
    parser = expat.ParserCreate()
    stack, spans, sender = [], [], {}
    previous_byte = previous_char = 0
    start = reference = None

    def position():
        nonlocal previous_byte, previous_char
        current = parser.CurrentByteIndex
        previous_char += len(raw[previous_byte:current].decode('utf-8'))
        previous_byte = current
        return previous_char

    def data(value):
        nonlocal start
        if start is None and reference is None:
            start = position()

    def flush(*args):
        nonlocal start
        if start is None:
            return
        path, role, entry = stack[-1]
        value = text[start:position()]
        if path and path[-1] in _AUTHOR_FIELDS:
            if path[:-1] == ('sender',):
                sender[path[-1]] = value
            elif entry is not None:
                entry[path[-1]] = value
        if role:
            spans.append((start, value, role, entry))
        start = None

    def enter(name, attributes):
        nonlocal reference
        flush()
        if len(stack) >= 64:
            raise ValueError('XML nesting exceeds 64 levels')
        if stack:
            parent, outer, entry = stack[-1]
            path = (*parent, name)
        else:
            outer, entry = DEFAULT, None
            path = (name,) if name in ('message', 'sender', *_HISTORY) else ()
        role = _role(path, HISTORY)
        if len(path) == 1 and name in _REFERENCE:
            reference = position() + 1 + len(name), bool(attributes)
        elif path == ('sender',):
            sender.update(attributes)
        elif path and path[0] in _HISTORY:
            if len(path) == 1 or (len(path) == 2 and name in ('item', 'entry', 'turn', 'message', 'msg')):
                entry = attributes
                role = HISTORY
        if contacts and ((outer == MESSAGE and name == 'sticker') or (outer == STICKER and name == 'ocr')):
            role = STICKER
        elif outer in (MESSAGE, STICKER, HISTORY, QUOTE, OCR) and name in _INLINE:
            role = _INLINE[name]
        elif outer in (QUOTE, OCR):
            role = outer
        stack.append((path, role, entry))

    def leave(name):
        nonlocal reference
        flush()
        path, role, _ = stack.pop()
        if len(path) == 1 and name in _REFERENCE:
            first, attributes = reference
            stop = position()
            if not attributes:
                first = text.index('>', first, stop) + 1
            spans.append((first, text[first:stop], role, None))
            reference = None

    def reject(*args):
        raise ValueError('XML declarations with external or custom entities are unsupported')

    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = parser.ExternalEntityRefHandler = reject
    parser.StartElementHandler, parser.EndElementHandler = enter, leave
    parser.CharacterDataHandler, parser.DefaultHandler = data, flush
    try:
        parser.Parse(text, True)
    except (expat.ExpatError, ValueError):
        return
    author = _identity(sender)
    for start, value, role, entry in spans:
        if entry is not None and _history_role(author, entry) == OTHER:
            role = OTHER
        _mark(marks, start, value, role, contacts)


def token_roles(state, text, offsets, *, contacts=False) -> list[int]:
    marks = bytearray(len(text))
    profile_check = False
    if isinstance(state, dict):
        _json_roles(state, marks, contacts)
        profile_check = state.get('join_check') is True or state.get('prewarm_check') is True
    elif isinstance(state, str) and text.lstrip().startswith('<'):
        _xml_roles(text, marks, contacts)
    else:
        return [DEFAULT] * (len(offsets) + 1)
    run_start, last_reference = [0] * len(marks), [-1] * len(marks)
    latest = -1
    for index, role in enumerate(marks):
        if index:
            run_start[index] = index if role != marks[index - 1] else run_start[index - 1]
        if role in (AD_REFERENCE, CLEAN_REFERENCE):
            latest = index
        last_reference[index] = latest
    roles = []
    for start, stop in offsets:
        role = DEFAULT
        if 0 <= start < stop <= len(marks):
            reference = last_reference[stop - 1]
            if reference >= start:
                role = marks[reference]
            elif run_start[stop - 1] <= start:
                role = marks[start]
        if role == LINKED and not contacts:
            role = PROFILE
        roles.append(DEFAULT if profile_check and role in (MESSAGE, STICKER) else role)
    return [*roles, DEFAULT]
