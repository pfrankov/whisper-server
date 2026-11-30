"""Hosted macOS model QA. Uses synthetic speech and the existing Fluid API suite."""
import json
import hashlib
import plistlib
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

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


def assert_incremental_transcript(body, assert_text=assert_sample_transcript):
    # SSE clients dispatch complete blocks, not individual data lines.
    blocks = body.replace('\r\n', '\n').replace('\r', '\n').split('\n\n')
    assert len(blocks) >= 2 and not blocks[-1], 'Incomplete SSE block'
    assert blocks[-2] in ('event: end\ndata:', 'event: end\ndata: '), 'Expected one final SSE end'
    deltas = []
    for block in blocks[:-2]:
        fields = [line for line in block.split('\n') if line and not line.startswith(':')]
        if not fields:
            continue
        assert all(line.startswith('data:') for line in fields), fields
        data = '\n'.join(line[5:].removeprefix(' ') for line in fields)
        payload = json.loads(data)
        assert 'error' not in payload, f"Streaming backend error: {payload['error']}"
        deltas.append(payload['text'])
    assert sum(bool(delta) for delta in deltas) > 1, deltas
    assert_text(''.join(deltas))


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
            check_unified_api(base, audio, evidence)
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
