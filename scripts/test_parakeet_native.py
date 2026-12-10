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

from test_live_models import smoke as smoke_live_model
from test_tinyasr_live import check_live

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


def check_cohere_api(base, samples, catalog):
    endpoint = base + '/v1/audio/transcriptions'
    upload = ['curl', '-sS', '--max-time', '600', '-F', f'file=@{samples}']
    for model in ('cohere-transcribe-2.0-nano', 'cohere-transcribe-2.0'):
        metadata = next(m for m in catalog if m['id'] == model)
        assert not metadata['default']
        assert metadata['supports_streaming'] is True
        assert metadata['supports_live_streaming'] is True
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
        events = assert_incremental_transcript(
            body, lambda text: assert_same_transcript(text, expected), minimum_chunks=1
        )
        speakers = events[0]['speaker_segments']
        assert speakers and all(s['speaker'] and 0 <= s['start'] < s['end'] <= 11.01 and s['text'] for s in speakers), speakers
        assert_reference_transcript(' '.join(s['text'] for s in speakers))
        print(f'{model}: JSON and SSE match, with real speaker intervals on SSE', flush=True)

    args = upload + ['-F', 'model=cohere-transcribe-2.0-nano']
    for option, message in (
        ('language=ru', 'Unsupported Cohere transcription language'),
        ('response_format=srt', 'Cohere supports text/json'),
        ('prompt=example', 'Cohere supports text/json'),
    ):
        result = run(args + ['-F', option, '-w', '\n%{http_code}', endpoint],
                     capture_output=True, text=True, timeout=30)
        body, status = result.stdout.rsplit('\n', 1)
        assert status == '400' and message in json.loads(body)['reason'], result.stdout

    result = run(args + ['--fail-with-body', '-F', 'language=auto', '-F', 'response_format=text', endpoint],
                 capture_output=True, text=True, timeout=610)
    assert_reference_transcript(result.stdout)
    print('Cohere: batch, SSE and Nano auto detection passed', flush=True)

def check_diarization_api(base, fixture):
    endpoint = base + '/v1/audio/transcriptions'
    with wave.open(str(fixture)) as recording:
        duration = recording.getnframes() / recording.getframerate()
    request = ['curl', '-fsS', '--max-time', '600', '-F', f'file=@{fixture}',
               '-F', 'language=en', '-F', 'diarize=true', '-F', 'response_format=json']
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
                    events = assert_incremental_transcript(
                        response.stdout, assert_nonempty_text, minimum_chunks=1
                    )
                    speakers = [speaker for event in events for speaker in event.get('speaker_segments', [])]
                else:
                    batch = json.loads(response.stdout)
                    assert_nonempty_text(batch['text'])
                    speakers = batch['speaker_segments']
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
    paper = {s['speaker'] for s in speakers if 'paper lantern' in s['text'].lower()}
    silver = {s['speaker'] for s in speakers if 'silver compass' in s['text'].lower()}
    assert paper and silver and paper.isdisjoint(silver), (model, speakers)


def check_cohere_live_api(base, samples, long_fixture):
    for model in ('cohere-transcribe-2.0-nano', 'cohere-transcribe-2.0'):
        smoke_live_model(base, samples, model, 'en', ['ask not', 'your country'])

    with wave.open(str(long_fixture)) as fixture:
        assert fixture.getnframes() / fixture.getframerate() > 13
    for model in ('cohere-transcribe-2.0-nano', 'cohere-transcribe-2.0'):
        smoke_live_model(base, long_fixture, model, 'en', ['paper lantern', 'silver compass'])


def assert_same_transcript(actual, expected):
    assert actual == expected, (actual, expected)


def assert_incremental_transcript(body, assert_text=assert_sample_transcript, *, minimum_chunks=2):
    # SSE clients dispatch complete blocks, not individual data lines.
    blocks = body.replace('\r\n', '\n').replace('\r', '\n').split('\n\n')
    assert len(blocks) >= 2 and not blocks[-1], 'Incomplete SSE block'
    assert blocks[-2] in ('event: end\ndata:', 'event: end\ndata: '), 'Expected one final SSE end'
    events = []
    for block in blocks[:-2]:
        fields = [line for line in block.split('\n') if line and not line.startswith(':')]
        if not fields:
            continue
        assert all(line.startswith('data:') for line in fields), fields
        data = '\n'.join(line[5:].removeprefix(' ') for line in fields)
        payload = json.loads(data)
        assert 'error' not in payload, f"Streaming backend error: {payload['error']}"
        events.append(payload)
    deltas = [event['text'] for event in events]
    assert sum(bool(delta) for delta in deltas) >= minimum_chunks, deltas
    assert_text(''.join(deltas))
    return events


def check_sse_fixtures():
    frames = (
        'data: {"text":"lazy dog"}\n',
        'data: {"text":" good day"}\n',
        'event: end\ndata: \n',
    )
    valid = '\n'.join(frames) + '\n'
    assert_incremental_transcript(valid)
    for name, body in (
        ('joined events', ''.join(frames) + '\n'),
        ('truncated end', valid[:-1]),
    ):
        try:
            assert_incremental_transcript(body)
        except AssertionError:
            continue
        raise AssertionError('Accepted malformed SSE: ' + name)
    print('SSE fixtures passed: valid stream, joined events, truncated end', flush=True)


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
    # Preserve the generated input for byte-for-byte reproduction on a physical Mac.
    synthetic_input = audio.read_bytes()
    (evidence / 'nemotron-unified-input-synthetic.wav').write_bytes(synthetic_input)
    print('Unified synthetic WAV SHA-256:', hashlib.sha256(synthetic_input).hexdigest(), flush=True)

    # The existing pinned whisper.cpp checkout contains the exact sample
    # already verified on the physical Mac. Keep the synthetic assertions too.
    reference_audio = audio.parent / 'whisper.cpp' / 'samples' / 'jfk.wav'
    reference_sha = hashlib.sha256(reference_audio.read_bytes()).hexdigest()
    assert reference_sha == '59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e', reference_sha
    print('Unified reference WAV SHA-256:', reference_sha, flush=True)

    streams = []
    for model, fixture, output, assert_text in (
        (unified_model, audio, 'nemotron-unified-canonical.sse', assert_sample_transcript),
        ('nemotron-unified', audio, 'nemotron-unified.sse', assert_sample_transcript),
        (unified_model, reference_audio, 'nemotron-unified-jfk.sse', assert_reference_transcript),
    ):
        streamed = run(['curl', '-fsS', '--max-time', '600', '-F', 'file=@' + str(fixture),
                        '-F', 'response_format=json', '-w', '\n%{content_type}', '-F', 'model=' + model,
                        '-F', 'language=en', '-F', 'stream=true', '-H', 'Accept: text/event-stream', url],
                       capture_output=True, text=True, timeout=620)
        stream_body, content_type = streamed.stdout.rsplit('\n', 1)
        (evidence / output).write_text(stream_body)
        streams.append((output, stream_body, content_type, assert_text))
    failures = []
    for output, stream_body, content_type, assert_text in streams:
        try:
            assert content_type.partition(';')[0].strip().lower() == 'text/event-stream', content_type
            assert_incremental_transcript(stream_body, assert_text)
        except (AssertionError, ValueError, KeyError) as error:
            failures.append(f'{output}: {error}')
        else:
            print(f'Debug: {output} incremental SSE passed', flush=True)
    assert not failures, '; '.join(failures)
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
    frame, text, first, terminators, pieces = [], [], None, 0, 0
    while raw := response.readline():
        line = raw.decode("utf-8").rstrip("\r\n")
        if line:
            frame.append(line)
            continue
        if any(row == "event: end" for row in frame):
            terminators += 1
        elif fields := [row[5:].removeprefix(" ") for row in frame if row.startswith("data:")]:
            if terminators:
                raise ValueError(f"{model}: received data after the terminal event")
            payload = json.loads("\n".join(fields))
            if "error" in payload:
                raise ValueError(f"{model}: {payload['error']}")
            piece = payload.get("text", "")
            if not isinstance(piece, str):
                raise ValueError(f"{model}: nonstring transcript delta")
            text.append(piece)
            if piece.strip():
                first = first or time.perf_counter_ns()
                pieces += 1
                if abandon_after_first:
                    return {"first_ms": (first - start) / 1e6, "transcript": "".join(text), "segments": pieces}
        frame = []
    end = time.perf_counter_ns()
    if not first or terminators != 1 or frame:
        raise ValueError(f"{model}: expected committed text and exactly one complete terminal event")
    return {"first_ms": (first - start) / 1e6, "total_ms": (end - start) / 1e6,
            "segments": pieces, "transcript": "".join(text)}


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
            if accept == 'text/event-stream':
                prelude, error, terminal, rest = failure.split('\n\n')
                assert prelude == ':ok' and terminal.rstrip() == 'event: end\ndata:'
                assert not rest and error.startswith('event: error\ndata: ')
                failure = error.removeprefix('event: error\ndata: ')
            assert json.loads(failure) == {'error': 'TinyASR could not transcribe the audio'}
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
            continued = timed_stream(12017, fixture.read_bytes(), 'tinyasr')
            assert continued['transcript'].startswith(abandoned['transcript'])
            assert_reference_transcript(continued['transcript'])
            (evidence / 'tinyasr-disconnect.json').write_text(json.dumps({
                'abandoned_after_first_sse': abandoned, 'next_request': continued
            }, indent=2))
    finally:
        long_tail.unlink(missing_ok=True)

    chunked = request('-f', '-F', 'model=tinyasr', '-F', 'language=en', '-F', 'stream=true',
                      '-F', 'response_format=json')
    assert ''.join(json.loads(line)['text'] for line in chunked.splitlines()) == report['text']

    for rejected in (['-F', 'language=ja'], ['-F', 'diarize=true'],
                     ['-F', 'stream=true', '-F', 'response_format=srt']):
        assert request('-F', 'model=tinyasr', '-o', '/dev/null', '-w', '%{http_code}', *rejected) == '400'
    print('TinyASR catalog, timestamped batch, incremental SSE, chunked output and rejection passed', flush=True)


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
    long_aiff = root / 'cohere-long.aiff'
    run(['say', '-v', voice, '-r', '150', '-o', str(long_aiff),
         'A paper lantern was hanging beside the front door when the guide arrived with twelve visitors '
         'who had all taken the early train from the city across the river and walked together '
         'through the quiet garden to look for a silver compass'])
    run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1',
         str(long_aiff), str(long_aiff.with_suffix('.wav'))])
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
        catalog = json.loads(ready.stdout)['data']
        (evidence / 'models.json').write_text(ready.stdout)
        assert next(m for m in catalog if m['id'] == models[0])['default']
        assert not next(m for m in catalog if m['id'] == models[1])['default']
        v3_aliases = next(m for m in catalog if m['id'] == models[1])['aliases']
        assert {'default', 'fluid-default'} <= set(v3_aliases)
        print(configuration + ': catalog, v2 persisted startup selection and v3 aliases passed', flush=True)
        reference = root / 'whisper.cpp/samples/jfk.wav'
        if configuration == 'Distribution':
            startup_stream = timed_stream(12017, reference.read_bytes(), 'tinyasr')
        check_tinyasr(base, catalog, reference, evidence)
        check_live(base, reference)
        # Existing validators cover all five formats, SSE/chunked and opt-in diarization.
        env = dict(os.environ, TEST_AUDIO=str(audio), FLUID_MODELS_OVERRIDE=','.join(models))
        with (evidence / 'api-suite.log').open('w') as output:
            run(['bash', 'test_api.sh', '--only=fluid'], env=env, stdout=output, stderr=subprocess.STDOUT, timeout=1800)
        print(configuration + ': Fluid suite passed for v2 and v3 (formats, streaming, diarization)', flush=True)
        if configuration == 'Debug':
            # One small model covers Whisper timestamps and both streaming transports.
            env = dict(os.environ, TEST_AUDIO=str(audio), WHISPER_MODELS_OVERRIDE='tiny-q5_1')
            with (evidence / 'whisper-api-suite.log').open('w') as output:
                run(['bash', 'test_api.sh', '--only=whisper'], env=env,
                    stdout=output, stderr=subprocess.STDOUT, timeout=900)
            print('Debug: Whisper Tiny API suite passed', flush=True)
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
                assert status == '400' and 'only text/json' in json.loads(body)['error']
        unified = next(m for m in catalog if m['id'] == unified_model)
        assert not unified['default'] and 'nemotron-unified' in unified['aliases']
        assert any(m['id'] == 'nemotron-3.5-asr-streaming-multilingual-0.6b' for m in catalog)
        if configuration == 'Debug':
            check_cohere_api(base, reference, catalog)
            check_unified_api(base, audio, evidence)
            failures = check_diarization_api(base, root / 'cohere-speakers.wav')
            try:
                check_cohere_live_api(base, reference, root / 'cohere-long.wav')
            except AssertionError as error:
                failures.append(str(error))
            assert not failures, '\n'.join(failures)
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
