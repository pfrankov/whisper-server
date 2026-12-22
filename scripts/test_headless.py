"""Verify the console and both live protocols with the actual models and jfk.wav."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import wave
from contextlib import closing
import errno
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import statistics
import socket
import subprocess
import tempfile
import time
import uuid

from openai_sse_contract import assert_transcript, read_stream
from test_live_models import smoke as check_live_model
from test_openai_realtime import check as check_realtime
from test_tinyasr_live import check_live, check_live_speakers


HOST = "127.0.0.1"
FIXTURE = Path(__file__).resolve().parents[1] / "jfk.wav"
MODEL = "tinyasr-en-ru-uk"
FAST = "tinyasr-fast"
WHISPER = "tiny-q5_1"
PARAKEET = "parakeet-tdt-0.6b-v3"
NEMOTRON = {"nemotron-speech-streaming-en-0.6b", "nemotron-3.5-asr-streaming-multilingual-0.6b"}
COHERE = "cohere-transcribe-2.0"
WINDOW_MODELS = {COHERE, COHERE + "-nano", "nemotron-labs-unified-asr-0.6b"}
ENDPOINT = "/v1/audio/transcriptions"


def check_text(text):
    normalized = " ".join(text.casefold().split())
    assert "ask not" in normalized and "your country" in normalized, text


def request(port, path, *, host=HOST, status=200, mime="application/json", audio=None, **fields):
    body = None
    headers = {}
    if audio is not None:
        boundary = uuid.uuid4().hex
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        body = b"".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in fields.items()
        )
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="jfk.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n').encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    with closing(HTTPConnection(host, port, timeout=300 if body else 5)) as connection:
        connection.request("POST" if body else "GET", path, body=body, headers=headers)
        with connection.getresponse() as response:
            data = response.read(1024 * 1024).decode()
            assert response.status == status, (path, fields, response.status, data[:500])
            assert response.headers.get_content_type() == mime, (fields, response.headers)
            return json.loads(data) if mime == "application/json" else data


def check_files(port, transcript):
    audio = FIXTURE.read_bytes()

    def post(fmt, mime="application/json", **options):
        return request(port, ENDPOINT, mime=mime, audio=audio, language="en", response_format=fmt, **options)

    for fields, status in (({"response_format": "invalid"}, 400), ({"model": "not-a-model"}, 404)):
        error = request(port, ENDPOINT, status=status, audio=audio, **fields)["error"]
        assert error["type"] == "invalid_request_error" and error["message"], error
        if status == 404:
            assert error["code"] == "model_not_found", error
    invalid = request(port, ENDPOINT, status=400, audio=b"not a WAV")["error"]
    assert invalid["type"] == "invalid_request_error" and "valid audio" in invalid["message"], invalid

    assert post("json")["text"].strip() == transcript
    assert post("text", "text/plain", model="tinyasr").strip() == transcript
    verbose = post("verbose_json", model=MODEL)
    assert verbose["text"].strip() == transcript and verbose["segments"], verbose
    for segment in verbose["segments"]:
        assert segment["text"] and 0 <= segment["start"] <= segment["end"], segment
    for fmt, mime, prefix in (("srt", "application/x-subrip", "1\n"), ("vtt", "text/vtt", "WEBVTT\n")):
        subtitles = post(fmt, mime)
        assert subtitles.startswith(prefix) and " --> " in subtitles, subtitles
        check_text(subtitles)
    stream = post("json", "text/event-stream", stream="true", model="tinyasr")
    events = assert_transcript(stream, check_text, minimum_deltas=2)
    assert events[-1]["text"].strip() == transcript
    options = dict(model=MODEL, chunking_strategy="auto")
    labeled = post("diarized_json", **options)
    assert labeled["task"] == "transcribe" and labeled["text"] == transcript
    assert {s["speaker"] for s in labeled["segments"]} == {"A"}
    events = read_stream(post("diarized_json", "text/event-stream", stream="true", **options))
    segments = [e for e in events if e["type"] == "transcript.text.segment"]
    deltas = [e for e in events if e["type"] == "transcript.text.delta"]
    assert segments == labeled["segments"]
    assert [d["segment_id"] for d in deltas] == [s["id"] for s in segments]
    assert "".join(d["delta"] for d in deltas) == events[-1]["text"] == transcript
    fast = post("verbose_json", model=FAST, **{"timestamp_granularities[]": "word"})
    check_text(fast["text"])
    assert fast["words"] and all(0 <= w["start"] <= w["end"] for w in fast["words"])
    stream = post("json", "text/event-stream", stream="true", model=FAST)
    events = assert_transcript(stream, check_text, minimum_deltas=2)
    assert events[-1]["text"] == fast["text"]
    check_backend(port, FAST)
    assert not request(port, ENDPOINT + f"/status?model={MODEL}")["resident"]
    check_text(post("json", model=FAST, prompt="America")["text"])
    fast_labels = post("diarized_json", model=FAST, chunking_strategy="auto")
    assert fast_labels["text"] == fast["text"] and {s["speaker"] for s in fast_labels["segments"]} == {"A"}
    # Switching back must neither borrow the fast decoder nor leak the prompt.
    assert post("json", model=MODEL)["text"].strip() == transcript
    assert not request(port, ENDPOINT + f"/status?model={FAST}")["resident"]
    check_text(post("json", model="tinyasr", prompt="America")["text"])
    # The body limit is shared by prompt and repeated keywords[] fields, before SSE starts.
    full = "\n".join(["term"] * 512)
    for options in ({"prompt": full, "keywords[]": "extra"}, {"prompt": "a" * 129, "stream": "true"}):
        invalid = request(port, ENDPOINT, audio=audio, model="tinyasr", language="en", status=400, **options)
        assert invalid["error"]["type"] == "invalid_request_error", invalid
    print("All six file formats, TinyASR vocabulary, diarized SSE and invalid requests passed.", flush=True)


def check_backend(port, name, *, live=False):
    mode = "live" if live else "batch"
    status = request(port, ENDPOINT + f"/status?model={name}&mode={mode}")
    assert status["resident"], status
    backend = status["backend"]
    if name in (WHISPER, PARAKEET):
        assert backend in {"metal", "vulkan", "cuda", "cpu"}, status
        if expected := os.environ.get("WHISPER_EXPECT_NATIVE"):
            assert backend == expected, status
    elif name in WINDOW_MODELS:
        assert backend in {"cuda", "rocm", "mps", "cpu"}, status
    else:
        assert backend == "cpu", status
    assert status["device"] == ("cpu" if backend == "cpu" else "gpu"), status
    if not live:
        entry = next(m for m in request(port, "/v1/models")["data"] if m["id"] == name)
        assert (entry["device"], entry["backend"]) == (status["device"], backend), entry
    print(f"{name} {mode} backend: {backend}", flush=True)


def recording(repeats=1, silent=False):
    output = io.BytesIO()
    with wave.open(str(FIXTURE)) as source, wave.open(output, "wb") as target:
        target.setparams(source.getparams())
        pcm = source.readframes(source.getnframes())
        target.writeframes((bytes(len(pcm)) if silent else pcm) * repeats)
    return output.getvalue()


def check_tinyasr_cuts(port):
    # Cross several acoustic cuts and the first irreversible stream commit.
    fields = dict(audio=recording(repeats=5), model="tinyasr", language="en")
    verbose = request(port, ENDPOINT, response_format="verbose_json",
                      **fields, **{"timestamp_granularities[]": "word"})
    words = verbose["words"]
    assert words[0]["start"] >= 0 and words[-1]["end"] > 50
    assert all(0 <= w["start"] <= w["end"] <= verbose["duration"] for w in words)
    assert all(a["end"] <= b["start"] + 0.0001 for a, b in zip(words, words[1:]))
    stream = request(port, ENDPOINT, response_format="json", stream="true", mime="text/event-stream", **fields)
    events = assert_transcript(stream, check_text, minimum_deltas=5)
    assert events[-1]["text"] == verbose["text"]
    assert verbose["text"].casefold().count("country") == 10
    status = request(port, ENDPOINT + "/status?model=tinyasr")
    assert status["backend"] in {"metal", "vulkan", "cpu"} and status["resident"], status
    assert status["device"] == ("cpu" if status["backend"] == "cpu" else "gpu"), status


def check_concurrency(port):
    # A long request owns the single upload slot. Control requests must complete
    # during native inference, including when a second upload is rejected.
    audio = recording(repeats=24)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(request, port, ENDPOINT, model=WHISPER, audio=audio, language="en")
        time.sleep(0.1)
        busy = request(port, ENDPOINT, status=429, audio=FIXTURE.read_bytes())
        assert busy["error"]["message"], busy
        start = time.monotonic()
        check_backend(port, WHISPER)
        elapsed = time.monotonic() - start
        assert not running.done(), "Catalog and status waited for native recognition to finish"
        check_text(running.result(timeout=240)["text"])
        print(f"Status and catalog during recognition: {elapsed * 1000:.1f} ms. Busy upload rejected.", flush=True)
    check_text(request(port, ENDPOINT, model=WHISPER, audio=FIXTURE.read_bytes(), language="en")["text"])


def check_native_models(port):
    for model in (WHISPER, PARAKEET):
        status_path = ENDPOINT + "/status?model=" + model
        inactive = request(port, status_path)
        assert inactive["resident"] is False and "backend" not in inactive and "device" not in inactive, inactive
        request(port, status_path + "&mode=live", status=400)
        options = {"model": model, "language": "en"}
        if model == WHISPER:
            options["prompt"] = "President Kennedy"
        audio = FIXTURE.read_bytes()
        verbose = request(port, ENDPOINT, audio=audio, response_format="verbose_json", **options)
        check_text(verbose["text"])
        assert verbose["segments"] and all(s["end"] >= s["start"] >= 0 for s in verbose["segments"])
        status = request(port, status_path)
        assert status["resident"] and status["availability"] == "local", status
        check_backend(port, model)
        events = request(port, ENDPOINT, audio=audio, stream="true", mime="text/event-stream", **options)
        assert_transcript(events, check_text, minimum_deltas=1)
        silent = request(port, ENDPOINT, audio=recording(silent=True), model=model, language="en")
        assert not silent["text"], silent
        if model == WHISPER:
            check_concurrency(port)
        print(f"{model} batch, silence and file SSE passed.", flush=True)
    assert not request(port, ENDPOINT + "/status?model=" + WHISPER)["resident"]
    if os.environ.get("WHISPER_RUNTIME_DIR") and (Path(os.environ["WHISPER_RUNTIME_DIR"]) / "speaker_turns.py").exists():
        options = dict(model=PARAKEET, audio=FIXTURE.read_bytes(), response_format="diarized_json")
        labeled = request(port, ENDPOINT, **options)
        check_text(labeled["text"])
        assert labeled["segments"] and labeled["segments"][0]["speaker"] == "A", labeled
        events = read_stream(request(port, ENDPOINT, **options, stream="true", mime="text/event-stream"))
        assert events[:-1] == labeled["segments"] and events[-1]["text"] == labeled["text"], events
        # Match the desktop wire contract: a successful labeled stream needs no status extension.
        assert "speaker_segments_status" not in events[-1]
        legacy = request(port, ENDPOINT, model=PARAKEET, audio=FIXTURE.read_bytes(), diarize="true")
        assert legacy["speaker_segments_status"] == "available" and legacy["speaker_segments"][0]["speaker"] == "A"
        print("Parakeet speaker segments and diarized SSE passed.", flush=True)
    for fmt in ("mp3", "m4a", "flac", "ogg", "webm"):
        with tempfile.TemporaryDirectory() as work:
            media = Path(work) / ("sample." + fmt)
            codec = ["-c:a", "libopus"] if fmt in ("ogg", "webm") else []
            subprocess.run(["ffmpeg", "-v", "error", "-i", FIXTURE, *codec, media], check=True, timeout=30)
            # Ignore the client-supplied filename. Decode the actual container.
            output = request(port, ENDPOINT, audio=media.read_bytes(), language="en")
            check_text(output["text"])
    print("Compressed audio passed for MP3, M4A, FLAC, OGG and WebM.", flush=True)


def check_server(process, port, transcript):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited during startup with status {process.returncode}")
        try:
            catalog = request(port, "/v1/models")
            break
        except ConnectionRefusedError:
            time.sleep(0.1)
    else:
        raise TimeoutError("Server did not start listening")

    entries = {item["id"]: item for item in catalog["data"]}
    optional = set()
    if root := os.environ.get("WHISPER_RUNTIME_DIR"):
        optional = {name for name in NEMOTRON if (Path(root) / name / "tokens.txt").exists()}
        optional.update(name for name in WINDOW_MODELS if (Path(root) / name / "model.safetensors").exists())
    required = {MODEL, FAST, WHISPER, "medium-q5_0", "large-v3-turbo-q5_0", "parakeet-tdt-0.6b-v2", PARAKEET}
    assert set(entries) == required | optional, entries.keys()
    assert {name for name, item in entries.items() if item["supports_live_streaming"]} == {MODEL} | (optional - {COHERE})
    fast = entries[FAST]
    assert fast["supports_streaming"] and fast["capabilities"]["allows_prompt"] and not fast["default"]
    assert fast["capabilities"]["file_formats"] == entries[MODEL]["capabilities"]["file_formats"]
    status = request(port, ENDPOINT + f"/status?model={FAST}&language=en")
    assert status["model"] == FAST and status["availability"] == "local"
    request(port, ENDPOINT + f"/status?model={FAST}&mode=live", status=400)
    model = entries[MODEL]
    assert model["id"] == MODEL and "tinyasr" in model["aliases"], model
    assert {"de", "ru", "uk", "en", "ja", "zh-Hant"} <= set(model["capabilities"]["language_codes"])
    assert model["capabilities"]["allows_prompt"] and "diarized_json" in model["capabilities"]["file_formats"]
    assert {k for k, item in entries.items() if item["capabilities"]["live_diarization"]} == {MODEL}
    assert catalog["defaults"] == dict.fromkeys(("batch", "file_stream", "live"), MODEL), catalog
    status = request(port, ENDPOINT + "/status?model=tinyasr")
    assert status["model"] == MODEL and status["mode"] == "batch" and status["availability"] == "local", status
    check_files(port, transcript)
    check_backend(port, MODEL)  # The short JFK recording must run on CPU.
    check_tinyasr_cuts(port)
    check_native_models(port)
    base = f"http://{HOST}:{port}"
    check_live(base, FIXTURE)
    assert request(port, ENDPOINT + "/status?mode=live&diarize=true")["availability"] == "local"
    check_live_speakers(base, FIXTURE)
    check_realtime(base, FIXTURE)
    for name in sorted(optional):
        check_optional(port, name)


def check_optional(port, name):
    base = f"http://{HOST}:{port}"
    status = request(port, ENDPOINT + "/status?model=" + name)
    assert status["availability"] == "local" and not status["resident"], status
    options = dict(model=name, audio=FIXTURE.read_bytes(), language="en")
    check_text(request(port, ENDPOINT, **options)["text"])
    check_backend(port, name)
    events = request(port, ENDPOINT, **options, stream="true", mime="text/event-stream")
    assert_transcript(events, check_text, minimum_deltas=2 if name == "nemotron-labs-unified-asr-0.6b" else 1)
    if name.startswith(COHERE) or name == "nemotron-speech-streaming-en-0.6b":
        request(port, ENDPOINT, model=name, audio=FIXTURE.read_bytes(), language="ru", status=400)
    if name.startswith(COHERE):
        request(port, ENDPOINT, **options, response_format="srt", status=400)
        if (Path(os.environ["WHISPER_RUNTIME_DIR"]) / "speaker_turns.py").exists():
            labeled = request(port, ENDPOINT, **options, diarize="true")
            assert labeled["speaker_segments"][0]["speaker"] == "A", labeled
            check_text(labeled["text"])
            labeled_sse = request(port, ENDPOINT, **options, response_format="diarized_json",
                                  stream="true", mime="text/event-stream")
            labels = read_stream(labeled_sse)
            assert labels[0]["speaker"] == "A", labels
            check_text(labels[-1]["text"])
    live = ENDPOINT + "/status?mode=live&model=" + name
    if name == COHERE:
        request(port, live, status=400)
        print(f"{name} batch and file SSE passed, live mode rejected.", flush=True)
        return
    assert request(port, live)["availability"] == "local"
    check_live_model(base, FIXTURE, name, "en", ["country"], on_ready=lambda: check_backend(port, name, live=True))
    check_realtime(base, FIXTURE, model=name, expected_model=name)
    print(f"{name} batch, SSE, native live and Realtime passed.", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Run without Python optimization so all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    models = args.models.resolve(strict=True)
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "WHISPER_API_KEY", "GIGAAM_ROOT")}
    with tempfile.TemporaryDirectory() as work:
        def run(*options):
            return subprocess.check_output([binary, *options], cwd=work, env=env, text=True, timeout=300).strip()

        assert run("--version").startswith("WhisperServer ")
        help_text = run("--help")
        assert "serve" in help_text and "transcribe" in help_text, help_text
        assert all(x in help_text for x in ("Metal", "Vulkan", "CUDA", "--tinyasr-backend", "without Python")), help_text
        assert "--diarize" in help_text and "TinyASR uses the CPU." not in help_text
        # Exercise adjacent model discovery when testing the staged distribution.
        model_options = [] if models == binary.parent / "TinyASRModels" else ["--models", models]
        transcript = run("transcribe", FIXTURE, "--language", "en", *model_options)
        check_text(transcript)
        print(f"CLI transcript: {transcript}", flush=True)
        # Explicit device selection must never silently measure a CPU pass.
        explicit = ["transcribe", FIXTURE, "--language", "en", "--offline", *model_options, "--tinyasr-backend"]
        assert run(*explicit, "cpu") == transcript
        for model in (MODEL, FAST):
            args = [*explicit, "cpu", "--model", model]
            measured = subprocess.run([binary, *args, "--benchmark", "2"], cwd=work, env=env, text=True,
                                      capture_output=True, check=True, timeout=90)
            timing = json.loads(measured.stderr)
            assert timing["model"] == model and timing["backend"] == "cpu"
            assert timing["runs"] == len(timing["recognition_s"]) == 2 and "model_s" not in timing
            assert timing["median_s"] == statistics.median(timing["recognition_s"]) > 0
            assert abs(timing["realtime_x"] * timing["median_s"] - timing["audio_s"]) < 1e-6
            assert measured.stdout.strip() == (transcript if model == MODEL else run(*args))
            check_text(measured.stdout)
        missing_gpu = subprocess.run(
            [binary, *explicit, "cuda"], cwd=work, env=dict(env, CUDA_VISIBLE_DEVICES="-1"),
            text=True, capture_output=True, timeout=30,
        )
        assert missing_gpu.returncode == 1 and "CUDA" in missing_gpu.stderr and not missing_gpu.stdout, missing_gpu
        local_env = {k: v for k, v in env.items() if k != "WHISPER_RUNTIME_DIR"}
        speaker_args = [binary, "transcribe", FIXTURE, "--language", "en", "--diarize", *model_options]
        labeled = json.loads(subprocess.check_output(speaker_args, cwd=work, env=local_env, timeout=300))
        assert labeled["text"] == transcript and {s["speaker"] for s in labeled["segments"]} == {"A"}
        invalid = subprocess.run([*speaker_args, "--format", "text"], cwd=work, env=local_env, text=True,
                                 capture_output=True, timeout=15)
        assert invalid.returncode == 1 and "diarized_json" in invalid.stderr and "runtime" not in invalid.stderr
        print("TinyASR CLI speaker labels without a Python worker passed.", flush=True)
        offline = [binary, "transcribe", FIXTURE, "--models", work, "--model", WHISPER, "--offline"]
        missing = subprocess.run(offline, cwd=work, env=env, text=True, capture_output=True, timeout=15)
        assert missing.returncode == 1 and "offline mode" in missing.stderr, missing
        damaged = Path(work) / ("ggml-" + WHISPER + ".bin")
        damaged.write_bytes(b"damaged")
        invalid = subprocess.run(offline, cwd=work, env=env, text=True, capture_output=True, timeout=15)
        assert invalid.returncode == 1 and "checksum failed" in invalid.stderr, invalid
        damaged.unlink()
        direct = run("transcribe", FIXTURE, "--language", "en", "--model", WHISPER, "--format", "json", *model_options)
        check_text(json.loads(direct)["text"])
        if root := env.get("WHISPER_RUNTIME_DIR"):
            if (Path(root) / "speaker_turns.py").exists():
                result = run("transcribe", FIXTURE, "--model", PARAKEET, "--format", "json",
                             "--diarize", *model_options)
                assert json.loads(result)["speaker_segments"][0]["speaker"] == "A", result
            for name in sorted(NEMOTRON | WINDOW_MODELS):
                if (Path(root) / name).is_dir():
                    check_text(run("transcribe", FIXTURE, "--model", name, "--language", "en", "--offline"))
        with socket.socket() as reservation:
            reservation.bind((HOST, 0))
            port = reservation.getsockname()[1]
            reservation.listen()
            for options, message in (
                (["--models", work], "Missing TinyASR resource"),
                (["--models", models, "--port", str(port)], "Address already in use"),
            ):
                failed = subprocess.run([binary, "serve", *options], cwd=work, env=env, text=True,
                                        capture_output=True, timeout=30)
                assert failed.returncode == 1 and message in failed.stderr, failed
        command = [binary, "serve", "--host", HOST, "--port", str(port), "--models", models]
        process = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL)
        try:
            check_server(process, port, transcript)
            assert process.poll() is None, "Server exited before SIGTERM"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    raise
        assert process.returncode == 0, process.returncode
        with socket.socket() as probe:
            probe.settimeout(2)
            assert probe.connect_ex((HOST, port)) == errno.ECONNREFUSED, "Server port still accepting connections"
    print("SIGTERM stopped the server and released its port.", flush=True)


if __name__ == "__main__":
    main()
