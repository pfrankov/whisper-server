"""Shared assertions for the WhisperServer OpenAI file SSE contract."""

import json


def parse_frame(block):
    fields = [line[5:].removeprefix(' ') for line in block.split('\n') if line.startswith('data:')]
    if not fields:
        return None
    item = json.loads('\n'.join(fields))
    kind = item['type']
    if kind == 'transcript.text.delta':
        assert isinstance(item['delta'], str), item
    elif kind == 'transcript.text.segment':
        assert item['id'] and item['speaker'] and 0 <= item['start'] < item['end'], item
        assert isinstance(item['text'], str), item
    elif kind == 'transcript.text.done':
        assert isinstance(item['text'], str), item
    elif kind == 'error':
        err = item['error']
        assert isinstance(err['message'], str) and err['message'], err
        assert isinstance(err['type'], str) and {'code', 'param'} <= set(err), err
    else:
        raise AssertionError(f'Unexpected file event {kind!r}')
    return item


def read_stream(body, *, success=True):
    blocks = body.replace('\r\n', '\n').replace('\r', '\n').split('\n\n')
    assert len(blocks) >= 2 and not blocks[-1], 'Incomplete SSE block'
    events = [event for block in blocks[:-1] if (event := parse_frame(block)) is not None]
    terminal = 'transcript.text.done' if success else 'error'
    assert events and events[-1]['type'] == terminal, events
    assert not any(e['type'] in ('error', 'transcript.text.done') for e in events[:-1]), events
    return events


def assert_transcript(body, check_text, *, minimum_deltas=0):
    events = read_stream(body)
    deltas = [event['delta'] for event in events if event['type'] == 'transcript.text.delta']
    assert sum(bool(piece) for piece in deltas) >= minimum_deltas, deltas
    final = events[-1]['text']
    if deltas:
        assert ''.join(deltas).strip() == final.strip(), (deltas, final)
    check_text(final)
    return events
