"""Smoke-test the real file endpoint with an unmodified pinned OpenAI Python SDK."""
import argparse
import base64
import io
import wave
from pathlib import Path
import time

from openai import BadRequestError, NotFoundError, OpenAI
from test_openai_realtime import pcm24k


def verify(base, audio, diarized):
    with OpenAI(base_url=base.rstrip('/') + '/v1', api_key='local-smoke-test', max_retries=0, timeout=180) as client:
        with audio.open('rb') as recording:
            batch = client.audio.transcriptions.create(model='tinyasr', file=recording, language='en')
        with audio.open('rb') as recording:
            with client.audio.transcriptions.create(
                model='tinyasr', file=recording, language='en', stream=True
            ) as reply:
                events = list(reply)
        assert events[-1].type == 'transcript.text.done'
        assert sum(event.type == 'transcript.text.delta' for event in events) >= 2
        assert ''.join(event.delta for event in events[:-1]) == events[-1].text
        assert events[-1].text == batch.text and 'ask not' in batch.text.lower()

        with audio.open('rb') as recording:
            verbose = client.audio.transcriptions.create(
                model='tinyasr', file=recording, language='en', response_format='verbose_json',
                timestamp_granularities=['segment']
            )
        assert verbose.text == batch.text and verbose.segments, verbose
        with audio.open('rb') as recording:
            timed = client.audio.transcriptions.create(
                model='gpt-transcribe', file=recording, response_format='verbose_json',
                timestamp_granularities=['word', 'segment'],
                extra_body={'keywords': ['America', 'country'], 'languages': ['en', 'ru']},
            )
        assert 'ask not' in timed.text.lower() and timed.segments and timed.words
        assert all(w.word and 0 <= w.start <= w.end <= timed.duration for w in timed.words)
        try:
            with audio.open('rb') as recording:
                client.audio.transcriptions.create(
                    model='tinyasr', file=recording, stream=True, include=['logprobs']
                )
        except BadRequestError as error:
            assert 'include' in str(error), error
        else:
            raise AssertionError('The server silently ignored bracketed include[]=logprobs')

        for file, model, message in (
            (('empty.wav', b''), 'tinyasr', 'empty'),
            (('invalid.wav', b'Not an audio file.'), 'tinyasr', 'valid audio'),
            (('unused.wav', b'not reached'), ' ', 'model must not be blank'),
        ):
            try:
                client.audio.transcriptions.create(model=model, file=file)
            except BadRequestError as error:
                assert error.type == 'invalid_request_error' and message in str(error), error
            else:
                raise AssertionError(f'Expected a typed request error: {message}')

        if diarized:
            # Use the public JFK fixture for a short enrollment clip. Send actual SDK array fields.
            crop = io.BytesIO()
            with wave.open(str(audio)) as source, wave.open(crop, 'wb') as target:
                target.setparams(source.getparams())
                target.writeframes(source.readframes(source.getframerate() * 7))
            known = dict(known_speaker_names=['Reader'],
                         known_speaker_references=['data:audio/wav;base64,' + base64.b64encode(crop.getvalue()).decode()])
            tiny = dict(model='tinyasr', language='en', response_format='diarized_json', chunking_strategy='auto')
            with audio.open('rb') as recording:
                tagged = client.audio.transcriptions.create(file=recording, **tiny, extra_body=known)
            assert tagged.text == batch.text and {s.speaker for s in tagged.segments} == {'Reader'}, tagged
            with audio.open('rb') as recording:
                with client.audio.transcriptions.create(
                    file=recording, **tiny, stream=True, extra_body=known
                ) as reply:
                    events = list(reply)
            assert events[-1].type == 'transcript.text.done' and events[-1].text == batch.text
            deltas = [e for e in events if e.type == 'transcript.text.delta']
            segments = [e for e in events if e.type == 'transcript.text.segment']
            assert [d.segment_id for d in deltas] == [s.id for s in segments]
            assert ''.join(d.delta for d in deltas) == batch.text
            assert {s.speaker for s in segments} == {'Reader'}
            with audio.open('rb') as recording:
                with client.audio.transcriptions.create(
                    model='parakeet-tdt-0.6b-v3', file=recording, language='en',
                    response_format='diarized_json', chunking_strategy='auto', stream=True
                ) as reply:
                    events = list(reply)
            assert events[-1].type == 'transcript.text.done' and 'ask not' in events[-1].text.lower()
            segments = [e for e in events[:-1] if e.type == 'transcript.text.segment']
            assert segments and all(s.id and s.speaker for s in segments), events

        try:
            with audio.open('rb') as recording:
                client.audio.transcriptions.create(model='unknown-local-asr-model', file=recording, stream=True)
        except NotFoundError as error:
            assert error.code == 'model_not_found' and error.param == 'model', error
        else:
            raise AssertionError('The SDK did not receive the typed HTTP model error')
    print('OpenAI SDK: batch, streamed deltas/done and HTTP errors passed')
    if diarized:
        print('OpenAI SDK: diarization passed')


def verify_realtime(base, audio):
    url = base.rstrip('/') + '/v1'
    websocket_url = 'ws' + url.removeprefix('http')
    with OpenAI(base_url=url, websocket_base_url=websocket_url,
                api_key='local-smoke-test', max_retries=0) as client:
        with client.realtime.connect(extra_query={'intent': 'transcription'}) as ws:
            assert ws.recv().type == 'session.created'
            ws.send({
                'type': 'session.update',
                'session': {
                    'type': 'transcription',
                    'audio': {'input': {
                        'format': {'type': 'audio/pcm', 'rate': 24000},
                        'transcription': {'model': 'tinyasr', 'language': 'en'},
                        'turn_detection': None,
                    }},
                },
            })
            assert ws.recv().type == 'session.updated'
            pcm = pcm24k(audio)
            start = time.monotonic()
            for offset in range(0, len(pcm), 4800):
                frame = pcm[offset:offset + 4800]
                time.sleep(max(0, start + (offset + len(frame)) / 48000 - time.monotonic()))
                ws.send({'type': 'input_audio_buffer.append', 'audio': base64.b64encode(frame).decode()})
            committed_at = time.monotonic()
            ws.send({'type': 'input_audio_buffer.commit'})
            committed = ws.recv()
            assert committed.type == 'input_audio_buffer.committed', committed
            added = ws.recv()
            assert added.type == 'conversation.item.added', added
            final = ws.recv()
            assert final.type == 'conversation.item.input_audio_transcription.completed', final
            assert final.item_id == committed.item_id == added.item.id and 'ask not' in final.transcript.lower()
            print(f'OpenAI SDK Realtime: commit to final {(time.monotonic() - committed_at) * 1000:.1f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base')
    parser.add_argument('audio', type=Path)
    parser.add_argument('--diarized', action='store_true')
    parser.add_argument('--realtime', action='store_true')
    args = parser.parse_args()
    verify(args.base, args.audio, args.diarized)
    if args.realtime:
        verify_realtime(args.base, args.audio)
