"""Hosted macOS model QA. Uses synthetic speech and the existing Fluid API suite."""
import json
import hashlib
import http.client
import statistics
import plistlib
import os
from pathlib import Path
import subprocess
import sys
import time
import wave
import uuid
import xml.etree.ElementTree as ET

from openai_sse_contract import assert_transcript, parse_frame, read_stream
from test_live_models import smoke as smoke_live_model
from test_tinyasr_live import check_live, check_live_speakers
from test_openai_realtime import check as check_openai_realtime

unified_model = 'nemotron-labs-unified-asr-0.6b'


def run(args, **kwargs):
    return subprocess.run(args, check=True, timeout=kwargs.pop('timeout', 60), **kwargs)


def assert_sample_transcript(text):
    # Check both clauses without treating the synthetic voice as an accuracy benchmark.
    normalized = ' '.join(text.lower().split())
    assert 'lazy dog' in normalized and 'good day' in normalized, normalized


def assert_reference_transcript(text):
    normalized = ' '.join(text.lower().split())
    assert 'ask not' in normalized and 'your country' in normalized, normalized


def check_cohere_api(base, samples):
    endpoint = base + '/v1/audio/transcriptions'
    upload = ['curl', '-sS', '--max-time', '600', '-F', f'file=@{samples}']
    for model in ('cohere-transcribe-2.0-nano', 'cohere-transcribe-2.0'):
        args = upload + ['-F', f'model={model}']

        # One request downloads the checkpoint into this app's cache.
        result = run(args + ['--fail-with-body', '-F', 'language=en-US', '-F', 'stream=false', endpoint],
                     capture_output=True, text=True, timeout=610)
        expected = json.loads(result.stdout)['text']
        assert_reference_transcript(expected)
        result = run(args + ['--fail-with-body', '-H', 'Accept: text/event-stream',
                             '-F', 'language=en-US', '-F', 'stream=true', '-F', 'diarize=true', '-D', '-', endpoint],
                     capture_output=True, text=True, timeout=610)
        headers, body = result.stdout.split('\n\n', 1)
        assert 'content-type: text/event-stream' in headers.lower(), headers
        events = assert_transcript(body, lambda text: assert_same_transcript(text, expected))
        speakers = [e for e in events if e['type'] == 'transcript.text.segment']
        assert speakers and all(s['speaker'] and 0 <= s['start'] < s['end'] <= 11.01 and s['text'] for s in speakers), speakers
        assert_reference_transcript(' '.join(s['text'] for s in speakers))
        print(f'{model}: JSON and SSE match, with real speaker intervals on SSE', flush=True)

    args = upload + ['-F', 'model=cohere-transcribe-2.0-nano']
    for option, message in (
        ('language=ru', 'Unsupported Cohere transcription language'),
        ('response_format=srt', 'Unsupported response_format'),
        ('prompt=example', 'prompt is not supported'),
    ):
        result = run(args + ['-F', option, '-w', '\n%{http_code}', endpoint],
                     capture_output=True, text=True, timeout=30)
        body, status = result.stdout.rsplit('\n', 1)
        assert status == '400' and message in json.loads(body)['error']['message'], result.stdout

    result = run(args + ['--fail-with-body', '-F', 'language=auto', '-F', 'response_format=text', endpoint],
                 capture_output=True, text=True, timeout=610)
    assert_reference_transcript(result.stdout)
    print('Cohere: batch, SSE and Nano auto detection passed', flush=True)

def check_model_readiness(base, catalog_response):
    endpoint = base + '/v1/audio/transcriptions'
    expected = {'batch': models[0], 'file_stream': models[0], 'live': 'tinyasr-en-ru-uk'}
    assert catalog_response['defaults'] == expected, catalog_response['defaults']
    assert catalog_response['stream_event_formats'] == ['openai']

    def status(query, code='200'):
        raw = run(['curl', '-sS', '--max-time', '20', '-w', '\n%{http_code}', endpoint + '/status?' + query],
                  capture_output=True, text=True, timeout=25).stdout
        body, actual = raw.rsplit('\n', 1)
        assert actual == code, raw
        return json.loads(body)

    for mode, model in expected.items():
        implicit = status('mode=' + mode)
        explicit = status('mode=' + mode + '&model=' + model)
        assert implicit['model'] == explicit['model'] == model
        assert implicit['mode'] == explicit['mode'] == mode
        assert implicit['availability'] == explicit['availability']
        assert 'initialized' not in implicit and 'initialized' not in explicit

    live = status('mode=live&model=tinyasr&language=en-US')
    assert live['model'] == expected['live'] and live['availability'] == 'local' and isinstance(live['resident'], bool)
    assert status('mode=live&model=tinyasr&language=ja')['availability'] in ('missing', 'local')
    assert status('model=tinyasr&language=ru&diarize=true')['availability'] in ('missing', 'local')
    assert status('mode=live&diarize=true')['availability'] in ('missing', 'local')
    for query in ('mode=live&model=parakeet-tdt-0.6b-v2', 'mode=live&model=gigaam-v4-rnnt&diarize=true',
                  'mode=live&model=tinyasr&language=zz', 'mode=batch&model=not-a-model'):
        assert status(query, '400')['error']['type'] == 'invalid_request_error'

    # The unpublished warm-up route must not be required or exposed.
    result = run(['curl', '-sS', '--max-time', '5', '-o', '/dev/null', '-w', '%{http_code}',
                  '-H', 'Content-Type: application/json', '-d', '{}', endpoint + '/prepare'],
                 capture_output=True, text=True, timeout=10)
    assert result.stdout == '404', result.stdout
    print('Per-mode defaults, canonical aliases and read-only status verified', flush=True)


def check_model_capabilities(base, fixture, catalog):
    lookup = {item['id']: item for item in catalog}
    for model, output, live, speakers in (
        ('tinyasr-en-ru-uk', 'incremental', True, ['json', 'verbose_json']),
        ('parakeet-tdt-0.6b-v2', 'final', False, ['json', 'verbose_json']),
        ('parakeet-tdt-0.6b-v3', 'final', False, ['json', 'verbose_json']),
        ('nemotron-speech-streaming-en-0.6b', 'final', True, ['json', 'verbose_json']),
        ('nemotron-3.5-asr-streaming-multilingual-0.6b', 'final', True, ['json', 'verbose_json']),
        ('nemotron-labs-unified-asr-0.6b', 'incremental', True, ['json', 'verbose_json']),
        ('cohere-transcribe-2.0-nano', 'final', True, ['json']),
        ('cohere-transcribe-2.0', 'final', False, ['json']),
    ):
        entry = lookup[model]
        data = entry['capabilities']
        assert data['stream_output'] == output, (model, data)
        assert data['live_audio'] is entry['supports_live_streaming'] is live, (model, data)
        assert data['live_diarization'] is (model == 'tinyasr-en-ru-uk'), (model, data)
        if model.startswith('cohere-'):
            assert entry['supports_streaming'] is True and not entry['default'], entry
        assert data['diarization_formats'] == (speakers + ['diarized_json'] if speakers else []), (model, data)
        assert data['stream_diarization_formats'] == (['json', 'diarized_json'] if speakers else []), (model, data)
        assert data['stream_formats'] == (['text', 'json', 'diarized_json'] if speakers else ['text', 'json']), (model, data)
        assert data['allows_prompt'] is (model == 'tinyasr-en-ru-uk'), (model, data)
        assert data.get('stream_output_with_diarization') == ('final' if speakers else None), (model, data)

    url = base + '/v1/audio/transcriptions'
    args = ['curl', '-sS', '--max-time', '30', '-F', f'file=@{fixture}', '-w', '\n%{http_code}']
    for model, flags, reason in (
        ('tinyasr-en-ru-uk', ('diarize=true', 'response_format=text'), 'diarize=true'),
        ('parakeet-tdt-0.6b-v3', ('diarize=true', 'response_format=text'), 'diarize=true'),
        ('cohere-transcribe-2.0-nano', ('response_format=srt',), 'Unsupported response_format'),
        ('parakeet-tdt-0.6b-v2', ('prompt=test',), 'prompt is not supported'),
        ('nemotron-speech-streaming-en-0.6b', ('language=ru',), 'Unsupported language'),
        ('not-a-model', (), 'is not available'),
    ):
        options = [item for flag in flags for item in ('-F', flag)]
        response = run(args + ['-F', f'model={model}', *options, url],
                       capture_output=True, text=True, timeout=35)
        body, status = response.stdout.rsplit('\n', 1)
        payload = json.loads(body)
        assert status == ('404' if model == 'not-a-model' else '400'), (model, payload)
        assert payload['error']['type'] == 'invalid_request_error' and reason in payload['error']['message'], payload

    full = 'cohere-transcribe-2.0'
    status = run(['curl', '-sS', '--max-time', '10', '-w', '\n%{http_code}',
                  url + '/status?mode=live&model=' + full],
                 capture_output=True, text=True, timeout=15)
    status_body, status_code = status.stdout.rsplit('\n', 1)
    assert status_code == '400', status.stdout
    error = json.loads(status_body)['error']
    assert error['type'] == 'invalid_request_error' and 'does not support live audio' in error['message'], error
    for mode in ('batch', 'file_stream'):
        response = run(['curl', '-fsS', '--max-time', '10', f'{url}/status?mode={mode}&model={full}'],
                       capture_output=True, text=True, timeout=15)
        status = json.loads(response.stdout)
        assert status['model'] == full and status['mode'] == mode, status
        assert status['availability'] in ('local', 'missing'), status

    for flag in ('diarize=invalid', 'response_format=text', 'prompt=test', 'model=' + full):
        result = run(['curl', '-sS', '--max-time', '10', '-o', '/dev/null', '-w', '%{http_code}',
                      '-H', 'Connection: Upgrade', '-H', 'Upgrade: websocket',
                      '-H', 'Sec-WebSocket-Version: 13', '-H', 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==',
                      url + '/live?' + flag], capture_output=True, text=True, timeout=15)
        assert result.stdout == '400', (flag, result.stdout)
    print('Model capability descriptors and unsupported HTTP/WebSocket options verified', flush=True)


def check_diarization_api(base, fixture):
    endpoint = base + '/v1/audio/transcriptions'
    with wave.open(str(fixture)) as recording:
        duration = recording.getnframes() / recording.getframerate()
    request = ['curl', '-fsS', '--max-time', '600', '-F', f'file=@{fixture}',
               '-F', 'language=en', '-F', 'response_format=diarized_json', '-F', 'chunking_strategy=auto']
    models = (
        'parakeet-tdt-0.6b-v2',
        'parakeet-tdt-0.6b-v3',
        'nemotron-speech-streaming-en-0.6b',
        'nemotron-3.5-asr-streaming-multilingual-0.6b',
        'nemotron-labs-unified-asr-0.6b',
        'cohere-transcribe-2.0-nano',
        'cohere-transcribe-2.0',
    )
    failures = []
    for model in models:
        args = request + ['-F', f'model={model}']
        for streaming in (False, True):
            mode = 'SSE' if streaming else 'JSON'
            flags = ['-F', 'stream=true', '-H', 'Accept: text/event-stream'] if streaming else []
            try:
                response = run(args + flags + [endpoint], capture_output=True, text=True, timeout=610)
                if streaming:
                    events = assert_transcript(response.stdout, assert_nonempty_text)
                    speakers = [e for e in events if e['type'] == 'transcript.text.segment']
                else:
                    batch = json.loads(response.stdout)
                    assert_nonempty_text(batch['text'])
                    assert batch['task'] == 'transcribe' and abs(batch['duration'] - duration) < 0.02, batch
                    speakers = batch['segments']
                assert_speaker_attribution(speakers, model, duration)
                print(f'{model}: two-speaker phrase attribution passed in {mode}', flush=True)
            except (AssertionError, KeyError, ValueError, subprocess.SubprocessError) as error:
                message = f'{model} {mode}: {error}'
                print(message, flush=True)
                failures.append(message)
    return failures


def assert_nonempty_text(text):
    assert text.strip(), 'No recognized text'


def assert_speaker_attribution(speakers, model, duration):
    assert speakers and all(
        s['speaker'] and 0 <= s['start'] < s['end'] <= duration + 0.01 and s['text'].strip()
        for s in speakers
    ), (model, speakers)
    # Either phrase identifies the first voice; "paper lantern" can be
    # misrecognized even when a model assigns the speaker correctly.
    first_anchors = ('paper lantern', 'arrived at the house')
    first = {s['speaker'] for s in speakers if any(anchor in s['text'].lower() for anchor in first_anchors)}
    second = {s['speaker'] for s in speakers if 'silver compass' in s['text'].lower()}
    assert first and second and first.isdisjoint(second), (model, speakers)


def check_cohere_live_api(base, samples, long_fixture):
    model = 'cohere-transcribe-2.0-nano'
    url = f'{base}/v1/audio/transcriptions/status?mode=live&language=en&model={model}'

    def availability():
        response = run(['curl', '-fsS', '--max-time', '10', url],
                       capture_output=True, text=True, timeout=15)
        return json.loads(response.stdout)['availability']

    # No explicit prepare or duplicate download on first live use.
    smoke_live_model(base, samples, model, 'en', ['ask not', 'your country'], cold=availability() == 'missing')
    after = availability()
    assert after == 'local', f'{model}: availability after the short live session is {after!r}'

    # The system TTS voice can render the old “long” fixture in only 11 s.
    # Replay the pinned speech twice, with a pause to exercise a second utterance.
    with wave.open(str(samples)) as source, wave.open(str(long_fixture), 'wb') as fixture:
        assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (1, 2, 16000)
        speech = source.readframes(source.getnframes())
        fixture.setparams(source.getparams())
        fixture.writeframes(speech + bytes(2 * 16000 * 2) + speech)
    with wave.open(str(long_fixture)) as fixture:
        duration = fixture.getnframes() / fixture.getframerate()
        assert duration == 24, f'Unexpected Cohere live fixture duration: {duration:.3f} s'
    final = smoke_live_model(base, long_fixture, model, 'en', ['ask not', 'your country'])
    assert ' '.join(final.casefold().split()).count('ask not') >= 2, (
        f'{model}: the final text must include the anchor in both utterances: {final!r}'
    )
    print(f'{model}: verified both utterances in the {duration:.0f} s live session', flush=True)


def assert_same_transcript(actual, expected):
    assert actual == expected, (actual, expected)


def assert_incremental_transcript(body, assert_text=assert_sample_transcript, *, minimum_chunks=2):
    return assert_transcript(body, assert_text, minimum_deltas=minimum_chunks)


def check_sse_fixtures():
    frames = (
        'data: {"type":"transcript.text.delta","delta":"lazy dog"}\n',
        'data: {"type":"transcript.text.delta","delta":" good day"}\n',
        'data: {"type":"transcript.text.done","text":"lazy dog good day"}\n',
    )
    valid = '\n'.join(frames) + '\n'
    assert_incremental_transcript(valid)
    for name, body in (
        ('joined events', ''.join(frames) + '\n'),
        ('truncated end', valid[:-1]),
    ):
        try:
            assert_incremental_transcript(body)
        except (AssertionError, KeyError, ValueError):
            continue
        raise AssertionError('Accepted malformed SSE: ' + name)
    print('OpenAI SSE fixtures passed: valid stream, joined events, truncated end', flush=True)


def check_unified_api(base, audio, evidence):
    url = base + '/v1/audio/transcriptions'
    request = ['curl', '-sS', '-F', 'file=@' + str(audio)]
    invalid = run(request + ['--max-time', '30', '-w', '\n%{http_code}', '-F', 'model=' + unified_model,
                             '-F', 'language=ja', '-F', 'stream=true', url],
                  capture_output=True, text=True)
    body, code = invalid.stdout.rsplit('\n', 1)
    assert code == '400' and 'Unsupported language' in body
    english = request + ['-f', '--max-time', '600', '-F', 'response_format=json']
    batch = run(english + ['-F', 'model=' + unified_model, '-F', 'language=en-US', url],
                capture_output=True, text=True, timeout=620)
    (evidence / 'nemotron-unified.json').write_text(batch.stdout)
    assert_sample_transcript(json.loads(batch.stdout)['text'])
    # The streaming encoder can miss macOS-synthesized speech that the batch
    # encoder recognizes. Use a fixed recording of real speech to verify SSE
    # through both model IDs; keep synthetic speech coverage for batch above.
    reference_audio = audio.parent / 'whisper.cpp' / 'samples' / 'jfk.wav'
    reference_sha = hashlib.sha256(reference_audio.read_bytes()).hexdigest()
    assert reference_sha == '59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e', reference_sha
    for model, output in (
        (unified_model, 'nemotron-unified-jfk.sse'),
        ('nemotron-unified', 'nemotron-unified-alias-jfk.sse'),
    ):
        streamed = run(['curl', '-fsS', '--max-time', '600', '-F', 'file=@' + str(reference_audio),
                        '-F', 'response_format=json', '-w', '\n%{content_type}', '-F', 'model=' + model,
                        '-F', 'language=en', '-F', 'stream=true', url],
                       capture_output=True, text=True, timeout=620)
        stream_body, content_type = streamed.stdout.rsplit('\n', 1)
        (evidence / output).write_text(stream_body)
        assert content_type.partition(';')[0].strip().lower() == 'text/event-stream', (model, content_type)
        try:
            assert_incremental_transcript(stream_body, assert_reference_transcript)
        except (AssertionError, KeyError, ValueError) as error:
            raise AssertionError(f'{output} ({model}): invalid incremental transcript: {error}') from error
        print(f'Debug: {output} incremental SSE passed', flush=True)
    voice_list = subprocess.check_output(['say', '-v', '?'], text=True).splitlines()
    russian_voice = next((row.split('ru_RU')[0].strip() for row in voice_list if 'ru_RU' in row), None)
    if russian_voice:
        aiff = audio.with_name('unified-ru.aiff')
        wav = aiff.with_suffix('.wav')
        fixture = Path(__file__).parent / 'fixtures' / 'nemotron-ru.txt'
        phrase = fixture.read_text(encoding='utf-8').removesuffix('\n')
        run(['say', '-v', russian_voice, '-r', '140', '-o', str(aiff), phrase])
        run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', str(aiff), str(wav)])
        russian = run(['curl', '-fsS', '--max-time', '180', '-F', 'file=@' + str(wav),
                       '-F', 'model=' + unified_model, '-F', 'language=ru', url],
                      capture_output=True, text=True, timeout=200)
        (evidence / 'nemotron-unified-ru.json').write_text(russian.stdout)
        assert any('\u0430' <= c <= '\u044f' for c in json.loads(russian.stdout)['text'].lower())
        print('Debug: Nemotron Labs Unified Russian JSON passed', flush=True)
    else:
        print('Debug: Russian voice unavailable, inference not verified', flush=True)
    print('Debug: Nemotron Labs Unified offline JSON and incremental SSE passed', flush=True)


def timed_stream(port, wav, model, *, abandon_after_first=False):
    boundary = uuid.uuid4().hex
    b = boundary.encode()
    fields = {"model": model, "language": "en", "stream": "true", "response_format": "json"}
    body = b"".join(
        b"--" + b + b"\r\n" + f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    )
    body += (b"--" + b + b'\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"'
             b"\r\nContent-Type: audio/wav\r\n\r\n" + wav + b"\r\n--" + b + b"--\r\n")
    connection = http.client.HTTPConnection("localhost", port, timeout=180)
    try:
        connection.putrequest("POST", "/v1/audio/transcriptions")
        connection.putheader("Content-Type", "multipart/form-data; boundary=" + boundary)
        connection.putheader("Content-Length", str(len(body)))
        connection.putheader("Accept", "text/event-stream")
        connection.endheaders()
        upload_begins = time.perf_counter_ns()
        connection.send(body)
        start = time.perf_counter_ns()
        with connection.getresponse() as response:
            if response.status != 200 or not response.getheader("Content-Type", "").startswith("text/event-stream"):
                raise ValueError(f"{model}: expected SSE, got {response.status}")
            metrics = read_sse(response, start, model, abandon_after_first=abandon_after_first)
            metrics["upload_write_ms"] = (start - upload_begins) / 1e6
            return metrics
    finally:
        connection.close()


def read_sse(response, start, model, *, abandon_after_first=False):
    frame, pieces, first, final = [], [], None, None
    while raw := response.readline():
        line = raw.decode("utf-8").rstrip("\r\n")
        if line:
            frame.append(line)
            continue
        event = parse_frame("\n".join(frame))
        frame = []
        if not event:
            continue
        assert final is None, (model, event)
        kind = event["type"]
        if kind == "error":
            raise ValueError(f"{model}: {event['error']}")
        if kind == "transcript.text.done":
            final = event["text"]
            first = first or time.perf_counter_ns()
        elif kind == "transcript.text.delta":
            pieces.append(event["delta"])
            if event["delta"].strip():
                first = first or time.perf_counter_ns()
                if abandon_after_first:
                    return {"first_ms": (first - start) / 1e6, "transcript": "".join(pieces), "segments": len(pieces)}
    end = time.perf_counter_ns()
    if not first or final is None or frame:
        raise ValueError(f"{model}: expected a final complete transcript event")
    return {"first_ms": (first - start) / 1e6, "total_ms": (end - start) / 1e6,
            "segments": len(pieces), "transcript": final}


def benchmark_streams(reference, evidence, startup_stream):
    # The macOS speech synthesizer is a transport fixture, not speech that
    # every model's VAD accepts. Derive a short case from the pinned real WAV.
    excerpt = evidence / 'jfk-first-4s.wav'
    with wave.open(str(reference), 'rb') as original, wave.open(str(excerpt), 'wb') as short:
        short.setparams(original.getparams())
        short.writeframes(original.readframes(4 * original.getframerate()))

    records = {}
    report = {
        'platform': subprocess.check_output(['sw_vers', '-productVersion'], text=True).strip(),
        'architecture': 'arm64', 'protocol': 'loopback upload write end to complete nonempty SSE event or EOF',
        'first_tinyasr_request_after_server_ready': startup_stream,
        'cases': records,
    }
    output = evidence / 'latency.json'
    try:
        for fixture in (excerpt, reference):
            audio = fixture.read_bytes()
            for model in ('tinyasr', 'tiny-q5_1', 'parakeet-tdt-0.6b-v3'):
                key = fixture.stem + ':' + model
                print(f'Benchmarking {key}', flush=True)
                runs = []
                case = {'sha256': hashlib.sha256(audio).hexdigest(), 'runs': runs}
                records[key] = case
                try:
                    case['warmup_or_model_switch'] = timed_stream(12017, audio, model)
                    for _ in range(10):
                        runs.append(timed_stream(12017, audio, model))
                except Exception as error:
                    case['error'] = str(error)
                    raise
                first = sorted(row['first_ms'] for row in runs)
                total = sorted(row['total_ms'] for row in runs)
                print(f'HTTP {key}: first p50 {statistics.median(first):.1f} ms, '
                      f'p95 {first[-1]:.1f} ms; total p50 {statistics.median(total):.1f} ms, '
                      f'p95 {total[-1]:.1f} ms', flush=True)
    finally:
        output.write_text(json.dumps(report, indent=2))


def check_openai_stream(base, fixture, evidence):
    endpoint = base + '/v1/audio/transcriptions'
    args = ['curl', '-fsS', '--max-time', '180', '-F', 'language=en', '-F', 'stream=true']

    def request(model, audio=fixture):
        result = run([*args, '-F', f'file=@{audio}', '-F', f'model={model}', '-D', '-', endpoint],
                     capture_output=True, text=True, timeout=190)
        headers, body = result.stdout.split('\n\n', 1)
        assert 'content-type: text/event-stream' in headers.lower(), headers
        return body

    assert_transcript(request('tinyasr'), assert_reference_transcript, minimum_deltas=2)
    assert_transcript(request('parakeet-tdt-0.6b-v3'), assert_reference_transcript)
    silence = evidence / 'silence-openai.wav'
    try:
        with wave.open(str(silence), 'wb') as quiet:
            quiet.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            quiet.writeframes(bytes(2 * 16000 * 3))
        for model in ('tinyasr', 'parakeet-tdt-0.6b-v3', 'tiny-q5_1'):
            frames = read_stream(request(model, silence))
            assert frames[-1]['type'] == 'transcript.text.done', (model, frames)
            if model == 'tiny-q5_1':
                assert len(frames) == 1 and frames[0]['text'] == '', frames
    finally:
        silence.unlink(missing_ok=True)

    invalid = evidence / 'invalid-openai.wav'
    try:
        invalid.write_text('This is not a WAV file.')
        refused = run(['curl', '-sS', '--max-time', '25', '-F', f'file=@{invalid}', '-F', 'model=tiny-q5_1',
                       '-w', '\n%{http_code}', endpoint], text=True, capture_output=True, timeout=30)
        body, status = refused.stdout.rsplit('\n', 1)
        assert status == '400' and json.loads(body)['error']['type'] == 'invalid_request_error'
        for model in ('tinyasr', 'parakeet-tdt-0.6b-v3', 'tiny-q5_1'):
            failure = read_stream(request(model, invalid), success=False)
            assert failure[-1]['error']['code'] == 'recognition_failed', (model, failure)
    finally:
        invalid.unlink(missing_ok=True)

    for fmt in ('srt', 'vtt', 'verbose_json'):
        result = run(['curl', '-sS', '--max-time', '30', '-F', f'file=@{fixture}', '-F', 'stream=true',
                      '-F', f'response_format={fmt}', '-w', '\n%{http_code}', endpoint],
                     capture_output=True, text=True, timeout=35)
        body, status = result.stdout.rsplit('\n', 1)
        assert status == '400' and json.loads(body)['error']['type'] == 'invalid_request_error', result.stdout

    if sdk_python := os.environ.get('OPENAI_SDK_TEST_PYTHON'):
        run([sdk_python, 'scripts/test_openai_sdk.py', base, str(fixture), '--diarized', '--realtime'], timeout=420)
    print('OpenAI SSE: incremental and final-only files, silence and failures verified', flush=True)


def wait_for_file_slot_after_disconnect(port):
    # The client closing its socket and the server releasing the lease are asynchronous.
    # Probe using multipart with no file, so retries never start another transcription.
    boundary = uuid.uuid4().hex
    body = f'--{boundary}--\r\n'.encode()
    deadline = time.monotonic() + 5
    while (remaining := deadline - time.monotonic()) > 0:
        connection = http.client.HTTPConnection('localhost', port, timeout=remaining)
        try:
            connection.request('POST', '/v1/audio/transcriptions', body, {
                'Content-Type': f'multipart/form-data; boundary={boundary}',
            })
            with connection.getresponse() as response:
                status, error = response.status, json.loads(response.read())['error']
        finally:
            connection.close()
        if status == 400:
            assert error['type'] == 'invalid_request_error', error
            return
        assert status == 429 and error['code'] == 'rate_limit_exceeded', (status, error)
        time.sleep(0.05)
    raise AssertionError('The file slot stayed busy for 5 seconds after closing the TinyASR stream')


def check_tinyasr(base, catalog, fixture, evidence):
    model = next(m for m in catalog if m['id'] == 'tinyasr-en-ru-uk')
    assert model['provider'] == 'tinyasr' and model['supports_streaming']
    assert not model['default'] and 'tinyasr' in model['aliases']
    endpoint = base + '/v1/audio/transcriptions'
    args = ['curl', '-sS', '--max-time', '180', '-F', 'file=@' + str(fixture), endpoint]

    def request(*options):
        return run(args[:-1] + list(options) + args[-1:], capture_output=True, text=True, timeout=190).stdout

    batch = request('-f', '-F', 'model=tinyasr-en-ru-uk', '-F', 'language=en', '-F', 'response_format=verbose_json')
    (evidence / 'tinyasr-batch.json').write_text(batch)
    report = json.loads(batch)
    assert_reference_transcript(report['text'])
    assert len(report['segments']) >= 2
    assert all(0 <= s['start'] <= s['end'] for s in report['segments'])

    fast = next(m for m in catalog if m['id'] == 'tinyasr-fast')
    assert fast['supports_streaming'] and not fast['supports_live_streaming'] and not fast['default']
    response = request('-f', '-F', 'model=tinyasr-fast', '-F', 'language=en', '-F', 'response_format=json')
    assert_reference_transcript(json.loads(response)['text'])
    assert request('-f', '-F', 'model=tinyasr', '-F', 'language=en', '-F',
                   'response_format=text').strip() == report['text'].strip()

    stream = request('-f', '-F', 'model=tinyasr', '-F', 'language=en-US', '-F', 'stream=true',
                     '-F', 'response_format=json', '-H', 'Accept: text/event-stream')
    (evidence / 'tinyasr-stream.sse').write_text(stream)
    assert_incremental_transcript(stream, assert_reference_transcript)

    # Decoding can fail after HTTP 200 and the SSE prelude were sent.
    invalid = evidence / 'invalid-tinyasr.wav'
    try:
        invalid.write_text('This is not a WAV file.')
        for accept in ('text/event-stream', 'application/json'):
            failure = run(['curl', '-fsS', '--max-time', '60', '-F', 'file=@' + str(invalid),
                           '-F', 'model=tinyasr', '-F', 'language=en', '-F', 'stream=true',
                           '-F', 'response_format=json', '-H', 'Accept: ' + accept, endpoint],
                          capture_output=True, text=True, timeout=70).stdout
            assert read_stream(failure, success=False)[-1]['error']['code'] == 'recognition_failed', failure
    finally:
        invalid.unlink(missing_ok=True)

    # A quiet tail must not change the first committed piece.
    long_tail = evidence / 'tinyasr-long-tail.wav'
    try:
        with wave.open(str(fixture), 'rb') as original, wave.open(str(long_tail), 'wb') as padded:
            assert original.getsampwidth() == 2  # zero bytes represent silence for signed PCM
            padded.setparams(original.getparams())
            padded.writeframes(original.readframes(original.getnframes()))
            padded.writeframes(bytes(original.getframerate() * original.getnchannels() * 2 * 45))
        tail_args = ['curl', '-fsS', '--max-time', '180', '-F', 'file=@' + str(long_tail), '-F',
                     'model=tinyasr', '-F', 'language=en', '-F', 'response_format=verbose_json', endpoint]
        padded_batch = run(tail_args, capture_output=True, text=True, timeout=190).stdout
        assert json.loads(padded_batch)['segments'][0] == report['segments'][0]
        if evidence.name == 'Distribution':
            abandoned = timed_stream(12017, long_tail.read_bytes(), 'tinyasr', abandon_after_first=True)
            wait_for_file_slot_after_disconnect(12017)
            continued = timed_stream(12017, fixture.read_bytes(), 'tinyasr')
            assert continued['transcript'].startswith(abandoned['transcript'])
            assert_reference_transcript(continued['transcript'])
            (evidence / 'tinyasr-disconnect.json').write_text(json.dumps({
                'abandoned_after_first_sse': abandoned, 'next_request': continued
            }, indent=2))
    finally:
        long_tail.unlink(missing_ok=True)

    with_no_accept = request('-f', '-F', 'model=tinyasr', '-F', 'language=en', '-F', 'stream=true',
                             '-F', 'response_format=json')
    assert read_stream(with_no_accept)[-1]['text'] == report['text']

    labeled = json.loads(request('-f', '-F', 'model=tinyasr', '-F', 'language=en', '-F', 'diarize=true'))
    assert labeled['text'] == report['text'] and {s['speaker'] for s in labeled['speaker_segments']} == {'A'}
    for rejected in (['-F', 'language=zz'], ['-F', 'diarize=true', '-F', 'response_format=text'],
                     ['-F', 'stream=true', '-F', 'response_format=srt']):
        assert request('-F', 'model=tinyasr', '-o', '/dev/null', '-w', '%{http_code}', *rejected) == '400'
    print('TinyASR catalog, timestamped batch, incremental SSE without negotiation and rejection passed', flush=True)


if sys.argv[1] in ('check-sse', 'prepare'):
    check_sse_fixtures()
    if sys.argv[1] == 'check-sse':
        sys.exit(0)

root = Path(os.environ['QA_ROOT'])
evidence = root / 'evidence'
audio = root / 'sample.wav'
models = ['parakeet-tdt-0.6b-v2', 'parakeet-tdt-0.6b-v3']


if sys.argv[1] == 'prepare':
    voices = subprocess.check_output(['say', '-v', '?'], text=True)
    voice = next(line.split('en_US')[0].strip() for line in voices.splitlines() if 'en_US' in line)
    run(['say', '-v', voice, '-r', '140', '-o', str(root / 'sample.aiff'),
         'The quick brown fox jumps over the lazy dog. Today is a good day to test speech recognition.'])
    run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', str(root / 'sample.aiff'), str(audio)])
    second_voice = next(line.split('en_GB')[0].strip() for line in voices.splitlines() if 'en_GB' in line)
    recordings = []
    for i, (speaker, phrase) in enumerate((
        (voice, 'Good morning everyone. There is a paper lantern hanging beside the front door. '
                'I remember seeing it when we arrived at the house yesterday afternoon.'),
        (second_voice, 'Thank you for the directions. I have a silver compass in my pocket. '
                       'Perhaps we can use it when we go for a walk in the garden later this evening.'),
    )):
        aiff = root / f'cohere-speaker-{i}.aiff'
        wav = aiff.with_suffix('.wav')
        run(['say', '-v', speaker, '-r', '150', '-o', str(aiff), phrase])
        run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', str(aiff), str(wav)])
        with wave.open(str(wav)) as segment:
            recordings.append(segment.readframes(segment.getnframes()))
    with wave.open(str(root / 'cohere-speakers.wav'), 'wb') as fixture:
        fixture.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        fixture.writeframes(bytes(16000) + bytes(48000).join(recordings) + bytes(16000))
    (evidence / 'voice.txt').write_text(voice)
    project = Path('WhisperServer.xcodeproj/project.pbxproj')
    old = '../../calls/whisper.cpp/build-apple/whisper.xcframework'
    source = project.read_text()
    assert source.count(old) == 1
    project.write_text(source.replace(old, str(root / 'whisper.cpp/build-apple/whisper.xcframework')))
    scheme = Path('WhisperServer.xcodeproj/xcshareddata/xcschemes/WhisperServer.xcscheme')
    tree = ET.parse(scheme)
    action = tree.getroot().find('TestAction')
    action.set('shouldUseLaunchSchemeArgsEnv', 'NO')
    env = ET.SubElement(action, 'EnvironmentVariables')
    ET.SubElement(env, 'EnvironmentVariable', key='PARAKEET_QA_AUDIO', value=str(audio), isEnabled='YES')
    # This checkout has no UI test sources; run the existing unit test target.
    for test in list(action.find('Testables')):
        if test.find('BuildableReference').get('BlueprintName') == 'WhisperServerUITests':
            action.find('Testables').remove(test)
    tree.write(scheme, encoding='unicode')
    sys.exit(0)

assert sys.argv[1] == 'api'
configuration = sys.argv[2] if len(sys.argv) > 2 else 'Debug'
assert configuration in ['Debug', 'Release', 'Distribution']
evidence = evidence / configuration
evidence.mkdir(parents=True, exist_ok=True)
bundle = root / 'DerivedData/Build/Products' / configuration / 'WhisperServer.app'
if configuration == 'Distribution':
    bundle = root / 'extracted/WhisperServer.app'
app = bundle / 'Contents/MacOS/WhisperServer'
info = plistlib.loads((bundle / 'Contents/Info.plist').read_bytes())
provenance = {
    'configuration': configuration,
    'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'executable_sha256': hashlib.sha256(app.read_bytes()).hexdigest(),
    'architecture': subprocess.check_output(['lipo', '-archs', str(app)], text=True).strip(),
    'version': info['CFBundleShortVersionString'],
    'build': info['CFBundleVersion'],
    'signing': 'ad-hoc; not notarized' if configuration == 'Distribution' else 'unsigned CI build',
}
debug_dylib = app.with_name('WhisperServer.debug.dylib')
if debug_dylib.is_file():
    provenance['debug_dylib_sha256'] = hashlib.sha256(debug_dylib.read_bytes()).hexdigest()
assert provenance['architecture'] == 'arm64'
(evidence / 'provenance.json').write_text(json.dumps(provenance, indent=2))
print(json.dumps(provenance), flush=True)
base = 'http://localhost:12017'
listener = subprocess.run(['lsof', '-nP', '-iTCP:12017', '-sTCP:LISTEN', '-t'], capture_output=True, text=True)
assert listener.returncode == 1 and not listener.stdout.strip(), 'Port 12017 already occupied'
# Use v2 for startup preparation and requests without a model parameter.
domain = 'pfrankov.WhisperServer'
if configuration == 'Distribution':
    # Seed only ordinary app preferences in its sandbox container on this disposable runner.
    preferences = Path.home() / 'Library/Containers/pfrankov.WhisperServer/Data/Library/Preferences'
    preferences.mkdir(parents=True, exist_ok=True)
    domain = str(preferences / 'pfrankov.WhisperServer')
run(['defaults', 'write', domain, 'selectedProvider', 'fluid'])
run(['defaults', 'write', domain, 'selectedFluidModelID', models[0]])
with (evidence / 'app.log').open('w') as log:
    process = subprocess.Popen([str(app)], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            assert process.poll() is None, 'App exited during startup'
            ready = subprocess.run(['curl', '-sf', '--max-time', '2', base + '/v1/models'], capture_output=True, text=True)
            if ready.returncode == 0:
                break
            time.sleep(1)
        else:
            raise AssertionError('Server startup timed out')
        catalog_response = json.loads(ready.stdout)
        catalog = catalog_response['data']
        (evidence / 'models.json').write_text(ready.stdout)
        assert next(m for m in catalog if m['id'] == models[0])['default']
        assert not next(m for m in catalog if m['id'] == models[1])['default']
        v3_aliases = next(m for m in catalog if m['id'] == models[1])['aliases']
        assert {'default', 'fluid-default'} <= set(v3_aliases)
        print(configuration + ': catalog, v2 persisted startup selection and v3 aliases passed', flush=True)
        reference = root / 'whisper.cpp/samples/jfk.wav'
        check_model_readiness(base, catalog_response)
        if configuration == 'Distribution':
            startup_stream = timed_stream(12017, reference.read_bytes(), 'tinyasr')
        check_tinyasr(base, catalog, reference, evidence)
        check_live(base, reference)
        check_live_speakers(base, reference)
        # Existing validators cover all five formats, standard SSE and opt-in diarization.
        env = dict(os.environ, TEST_AUDIO=str(audio), FLUID_MODELS_OVERRIDE=','.join(models))
        with (evidence / 'api-suite.log').open('w') as output:
            run(['bash', 'test_api.sh', '--only=fluid'], env=env, stdout=output, stderr=subprocess.STDOUT, timeout=1800)
        print(configuration + ': Fluid suite passed for v2 and v3 (formats, streaming, diarization)', flush=True)
        if configuration == 'Debug':
            # One small model covers Whisper timestamps and both streaming transports.
            env = dict(os.environ, TEST_AUDIO=str(audio), WHISPER_MODELS_OVERRIDE='tiny-q5_1')
            whisper_suite_log = evidence / 'whisper-api-suite.log'
            try:
                with whisper_suite_log.open('w') as output:
                    run(['bash', 'test_api.sh', '--only=whisper'], env=env,
                        stdout=output, stderr=subprocess.STDOUT, timeout=900)
            except subprocess.CalledProcessError:
                print('\n'.join(whisper_suite_log.read_text().splitlines()[-25:]), flush=True)
                for line in (evidence / 'app.log').read_text(errors='replace').splitlines():
                    if 'request-id=upload-admission-' in line and '-held-' in line:
                        print(line, flush=True)
                raise
            print('Debug: Whisper Tiny API suite passed', flush=True)
            check_openai_stream(base, reference, evidence)
            check_openai_realtime(base, reference)
        for model in [None, models[1], models[0], 'default', 'fluid-default']:
            args = ['curl', '-sf', '--max-time', '180', '-F', 'file=@' + str(audio), '-F', 'response_format=json']
            if model:
                args += ['-F', 'model=' + model]
            result = run(args + [base + '/v1/audio/transcriptions'], capture_output=True, text=True, timeout=190)
            assert json.loads(result.stdout)['text'].strip()
            (evidence / ((model or 'selected') + '.json')).write_text(result.stdout)
            print(configuration + ': transcription passed for ' + (model or 'persisted selection'), flush=True)
        for model in models:
            for fmt in ['srt', 'vtt', 'verbose_json']:
                result = run(['curl', '-sS', '--max-time', '30', '-w', '\n%{http_code}',
                              '-F', 'file=@' + str(audio), '-F', 'model=' + model, '-F', 'stream=true',
                              '-F', 'response_format=' + fmt, base + '/v1/audio/transcriptions'], capture_output=True, text=True)
                body, status = result.stdout.rsplit('\n', 1)
                assert status == '400' and 'allowed: text, json' in json.loads(body)['error']['message']
        unified = next(m for m in catalog if m['id'] == unified_model)
        assert not unified['default'] and 'nemotron-unified' in unified['aliases']
        assert any(m['id'] == 'nemotron-3.5-asr-streaming-multilingual-0.6b' for m in catalog)
        if configuration == 'Debug':
            check_model_capabilities(base, reference, catalog)
            check_cohere_api(base, reference)
            check_unified_api(base, audio, evidence)
            failures = check_diarization_api(base, root / 'cohere-speakers.wav')
            assert not failures, '\n'.join(failures)
            check_cohere_live_api(base, reference, evidence / 'cohere-long.wav')
        print(configuration + ': six timestamp-streaming rejections passed', flush=True)
        (evidence / 'api-passed.txt').write_text('Fluid suite, selected/default aliases, sequential switching and timestamp streaming rejection passed.\n')
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

if configuration == 'Distribution':
    # Relaunch to verify the signed app still restores the seeded v2 preference.
    with (evidence / 'relaunch.log').open('w') as log:
        process = subprocess.Popen([str(app)], stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                assert process.poll() is None, 'App exited during relaunch'
                result = subprocess.run(['curl', '-sf', '--max-time', '2', base + '/v1/models'], capture_output=True, text=True)
                if result.returncode == 0:
                    break
                time.sleep(1)
            else:
                raise AssertionError('Relaunch timed out')
            catalog = json.loads(result.stdout)['data']
            assert next(m for m in catalog if m['id'] == models[0])['default']
            (evidence / 'persisted-relaunch.json').write_text(result.stdout)
            # Requesting Whisper updates the selected provider by design. Only
            # benchmark after verifying the untouched preference across restart.
            benchmark_streams(reference, evidence, startup_stream)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    proof_path = root / 'distribution/build-provenance.json'
    proof = json.loads(proof_path.read_text())
    assert proof['executable_sha256'] == hashlib.sha256(app.read_bytes()).hexdigest()
    run(['codesign', '--verify', '--deep', '--strict', str(bundle)])
    proof['validation'] = 'Extracted signed app: metadata, signature, entitlements, hashes, v2/v3 API formats, streaming, aliases and persisted relaunch passed.'
    proof_path.write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2), flush=True)
