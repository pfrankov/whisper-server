#!/bin/bash

# Whisper Server API Test Script
# Strengthened validations for Whisper/Fluid providers

set -euo pipefail

SERVER_URL="${SERVER_URL:-http://localhost:12017}"
TEST_AUDIO="${TEST_AUDIO:-jfk.wav}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS_JSON_PATH="$SCRIPT_DIR/WhisperServer/Models.json"
FLUID_SOURCE_PATH="$SCRIPT_DIR/WhisperServer/Platform/macOS/Engines/FluidTranscriptionService.swift"

WHISPER_MODELS=()
if [ -f "$MODELS_JSON_PATH" ]; then
    export MODELS_JSON_PATH
    while IFS= read -r line; do
        [ -n "$line" ] && WHISPER_MODELS+=("$line")
    done < <(
        python3 - <<'PY'
import json, os
path = os.environ.get("MODELS_JSON_PATH")
if not path or not os.path.exists(path):
    raise SystemExit
with open(path, "r", encoding="utf-8") as handle:
    try:
        data = json.load(handle)
    except Exception:
        raise SystemExit
for model in data:
    mid = model.get("id")
    if mid:
        print(mid)
PY
    )
    unset MODELS_JSON_PATH
fi

if [ -n "${WHISPER_MODELS_OVERRIDE:-}" ]; then
    IFS=',' read -r -a WHISPER_MODELS <<< "$WHISPER_MODELS_OVERRIDE"
fi

if [ ${#WHISPER_MODELS[@]} -eq 0 ]; then
    WHISPER_MODELS=("tiny-q5_1")
fi

FLUID_MODELS=()
if [ -f "$FLUID_SOURCE_PATH" ]; then
    export FLUID_SOURCE_PATH
    while IFS= read -r line; do
        [ -n "$line" ] && FLUID_MODELS+=("$line")
    done < <(
        python3 - <<'PY'
import os, re
path = os.environ.get("FLUID_SOURCE_PATH")
if not path or not os.path.exists(path):
    raise SystemExit
with open(path, 'r', encoding='utf-8') as handle:
    contents = handle.read()

pattern = re.compile(r'ModelDescriptor\(\s*id:\s*"([^"]+)"', re.DOTALL)
seen = set()
for model_id in pattern.findall(contents):
    if not model_id.startswith("cohere-transcribe-2.0") and model_id not in seen:
        print(model_id)
        seen.add(model_id)
PY
    )
    unset FLUID_SOURCE_PATH
fi

if [ -n "${FLUID_MODELS_OVERRIDE:-}" ]; then
    IFS=',' read -r -a FLUID_MODELS <<< "$FLUID_MODELS_OVERRIDE"
fi

TEST_FAILURES=0
LAST_BODY=""
LAST_STATUS=""
LAST_HEADERS=""
CURL_ERROR=""

render_command() {
    local cmd="curl"
    for arg in "$@"; do
        local escaped=${arg//"/\\"}
        cmd+=" \"$escaped\""
    done
    printf '%s' "$cmd"
}

record_pass() {
    printf "%b✅ PASS:%b %s\n" "$GREEN" "$NC" "$1"
}

record_fail() {
    TEST_FAILURES=1
    printf "%b❌ FAIL:%b %s\n" "$RED" "$NC" "$1"
    if [ -n "$2" ]; then
        printf "   %s\n" "$2"
    fi
}

AVAILABLE_GROUPS=("models" "whisper" "whisper-concurrency" "fluid" "negative")
SELECTED_GROUPS=()

usage() {
    local exit_code="${1:-0}"
    cat <<'EOF'
Usage: ./test_api.sh [--only groups] [--list-groups] [--help]

Options:
  --only groups     Comma-separated list of test groups to run.
                    Use --list-groups to see all available options.
  --list-groups     Show available test groups and exit.
  -h, --help        Show this help message and exit.

Examples:
  ./test_api.sh --only=whisper            # run full Whisper suite only
  ./test_api.sh --only=whisper-concurrency # run only the parallel Whisper test
  ./test_api.sh --only=models,negative    # run specific groups
EOF
    exit "$exit_code"
}

list_groups() {
    printf "Available test groups:\n"
    printf "  models                - GET /v1/models smoke test\n"
    printf "  whisper               - Full Whisper provider suite\n"
    printf "  whisper-concurrency   - Parallel Whisper transcription test\n"
    printf "  fluid                 - Full Fluid provider suite\n"
    printf "  negative              - Negative-path error responses\n"
}

canonicalize_group() {
    local raw="$1"
    local lowered
    lowered=$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')
    case "$lowered" in
        all|everything)
            printf 'all\n'
            ;;
        models|model|catalog)
            printf 'models\n'
            ;;
        whisper|whisper-all|whisperfull|whisper_suite)
            printf 'whisper\n'
            ;;
        whisper-concurrency|whisper_parallel|whisper-parallel|parallel|concurrency)
            printf 'whisper-concurrency\n'
            ;;
        fluid|fluidaudio)
            printf 'fluid\n'
            ;;
        negative|negatives|errors|error-cases)
            printf 'negative\n'
            ;;
        *)
            return 1
            ;;
    esac
}

add_selected_groups_from_csv() {
    local csv="$1"
    if [ -z "$csv" ]; then
        SELECTED_GROUPS=()
        return
    fi

    local IFS=','
    local -a raw_items=()
    read -r -a raw_items <<< "$csv"

    local -a new_selection=()
    if [ ${#SELECTED_GROUPS[@]} -gt 0 ]; then
        new_selection+=("${SELECTED_GROUPS[@]}")
    fi
    for item in "${raw_items[@]}"; do
        local trimmed
        trimmed=$(printf '%s' "$item" | tr -d '[:space:]')
        if [ -z "$trimmed" ]; then
            continue
        fi
        local canonical
        if ! canonical=$(canonicalize_group "$trimmed"); then
            printf "Unknown test group: %s\n" "$trimmed" >&2
            usage 1
        fi
        if [ "$canonical" = "all" ]; then
            SELECTED_GROUPS=()
            return
        fi
        local exists=0
        if [ ${#new_selection[@]} -gt 0 ]; then
            for existing in "${new_selection[@]}"; do
                if [ "$existing" = "$canonical" ]; then
                    exists=1
                    break
                fi
            done
        fi
        if [ $exists -eq 0 ]; then
            new_selection+=("$canonical")
        fi
    done
    if [ ${#new_selection[@]} -gt 0 ]; then
        SELECTED_GROUPS=("${new_selection[@]}")
    else
        SELECTED_GROUPS=()
    fi
}

should_run_group() {
    local group="$1"
    if [ ${#SELECTED_GROUPS[@]} -eq 0 ]; then
        return 0
    fi
    for candidate in "${SELECTED_GROUPS[@]}"; do
        if [ "$candidate" = "$group" ]; then
            return 0
        fi
    done
    return 1
}

parse_cli_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --help|-h)
                usage 0
                ;;
            --list-groups)
                list_groups
                exit 0
                ;;
            --only=*)
                add_selected_groups_from_csv "${1#*=}"
                ;;
            --only)
                if [[ $# -lt 2 ]]; then
                    printf "--only requires an argument\n" >&2
                    usage 1
                fi
                shift
                add_selected_groups_from_csv "$1"
                ;;
            --)
                shift
                break
                ;;
            -*)
                printf "Unknown option: %s\n" "$1" >&2
                usage 1
                ;;
            *)
                printf "Unexpected argument: %s\n" "$1" >&2
                usage 1
                ;;
        esac
        shift
    done
    if [[ $# -gt 0 ]]; then
        printf "Unexpected arguments after options: %s\n" "$*" >&2
        usage 1
    fi
}

run_curl_basic() {
    set +e
    local response
    response=$(curl -sS -w '\n%{http_code}' "$@" 2>&1)
    local exit_code=$?
    set -e
    if [ $exit_code -ne 0 ]; then
        CURL_ERROR="$response"
        LAST_BODY=""
        LAST_STATUS=""
        return 1
    fi
    LAST_STATUS="${response##*$'\n'}"
    LAST_BODY="${response%$'\n'$LAST_STATUS}"
    CURL_ERROR=""
    return 0
}

run_curl_with_headers() {
    local header_file
    header_file=$(mktemp)
    set +e
    local response
    response=$(curl -sS -D "$header_file" -w '\n%{http_code}' "$@" 2>&1)
    local exit_code=$?
    set -e
    if [ $exit_code -ne 0 ]; then
        CURL_ERROR="$response"
        LAST_BODY=""
        LAST_STATUS=""
        LAST_HEADERS=""
        rm -f "$header_file"
        return 1
    fi
    LAST_STATUS="${response##*$'\n'}"
    LAST_BODY="${response%$'\n'$LAST_STATUS}"
    LAST_HEADERS=$(tr -d '\r' < "$header_file")
    CURL_ERROR=""
    rm -f "$header_file"
    return 0
}

validate_json_text() {
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
try:
    data = json.loads(body)
except Exception as exc:
    print(f"JSON decode failed: {exc}", file=sys.stderr)
    sys.exit(1)
text = data.get("text")
if not isinstance(text, str) or not text.strip():
    print("Field 'text' missing or empty", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
}

validate_json_text_no_speakers() {
    if ! validate_json_text; then
        return 1
    fi
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
data = json.loads(body)
if "speaker_segments" in data:
    print("Unexpected 'speaker_segments' field in default JSON response", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
}

validate_json_text_with_speakers() {
    if ! validate_json_text; then
        return 1
    fi
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
data = json.loads(body)
segments = data.get("speaker_segments")
if not isinstance(segments, list):
    print("'speaker_segments' missing or not a list", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
}

validate_text_plain() {
    local trimmed
    trimmed=$(printf '%s' "$LAST_BODY" | tr -d '\r')
    if [ -z "${trimmed//[[:space:]]/}" ]; then
        printf 'Plain text body is empty\n' >&2
        return 1
    fi
    if [[ $trimmed == \{* ]]; then
        printf 'Plain text response unexpectedly looks like JSON\n' >&2
        return 1
    fi
    return 0
}

validate_verbose_json() {
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
try:
    data = json.loads(body)
except Exception as exc:
    print(f"Verbose JSON decode failed: {exc}", file=sys.stderr)
    sys.exit(1)
if "text" not in data or not isinstance(data["text"], str):
    print("Verbose JSON missing 'text' field", file=sys.stderr)
    sys.exit(1)
segments = data.get("segments")
if not isinstance(segments, list) or not segments:
    print("Verbose JSON missing non-empty 'segments' array", file=sys.stderr)
    sys.exit(1)
for idx, seg in enumerate(segments):
    if not isinstance(seg, dict):
        print(f"Segment {idx} is not an object", file=sys.stderr)
        sys.exit(1)
    for key in ("start", "end", "text"):
        if key not in seg:
            print(f"Segment {idx} missing '{key}'", file=sys.stderr)
            sys.exit(1)
    if not isinstance(seg["text"], str) or not seg["text"].strip():
        print(f"Segment {idx} has empty text", file=sys.stderr)
        sys.exit(1)
sys.exit(0)
PY
}

validate_verbose_json_with_speakers() {
    if ! validate_verbose_json; then
        return 1
    fi
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
data = json.loads(body)
segments = data.get("speaker_segments")
if not isinstance(segments, list):
    print("'speaker_segments' missing or not a list in verbose JSON", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
}

validate_verbose_json_no_speakers() {
    if ! validate_verbose_json; then
        return 1
    fi
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
data = json.loads(body)
if "speaker_segments" in data:
    print("Unexpected 'speaker_segments' field in verbose JSON response", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
}

validate_json_error() {
    BODY="$LAST_BODY" python3 - <<'PY'
import json, os, sys
body = os.environ.get("BODY", "")
try:
    data = json.loads(body)
except Exception as exc:
    print(f"Error JSON decode failed: {exc}", file=sys.stderr)
    sys.exit(1)

err = data.get("error")
reason = data.get("reason")
if isinstance(err, dict) and err.get("message") and err.get("type"):
    sys.exit(0)
if isinstance(err, str) and err.strip():
    sys.exit(0)
if isinstance(err, bool) and err:
    if isinstance(reason, str) and reason.strip():
        sys.exit(0)
    print("Error response missing non-empty 'reason'", file=sys.stderr)
    sys.exit(1)
print("Error response missing 'error' field", file=sys.stderr)
sys.exit(1)
PY
}

validate_srt_plain() {
    if [[ $LAST_BODY != *"-->"* ]]; then
        printf 'SRT body missing timestamp separator\n' >&2
        return 1
    fi
    if [[ $LAST_BODY != *"00:"* ]]; then
        printf 'SRT body missing hours marker\n' >&2
        return 1
    fi
    if [[ ! $LAST_BODY =~ [[:alpha:]] ]]; then
        printf 'SRT body missing readable transcript text\n' >&2
        return 1
    fi
    if [[ $LAST_BODY == *"▁"* ]]; then
        printf 'SRT body contains unexpected subword markers\n' >&2
        return 1
    fi
    return 0
}

validate_vtt_plain() {
    if [[ $LAST_BODY != WEBVTT* ]]; then
        printf 'VTT body missing WEBVTT header\n' >&2
        return 1
    fi
    if [[ $LAST_BODY != *"-->"* ]]; then
        printf 'VTT body missing timestamp separator\n' >&2
        return 1
    fi
    if [[ ! $LAST_BODY =~ [[:alpha:]] ]]; then
        printf 'VTT body missing readable transcript text\n' >&2
        return 1
    fi
    if [[ $LAST_BODY == *"▁"* ]]; then
        printf 'VTT body contains unexpected subword markers\n' >&2
        return 1
    fi
    return 0
}

validate_sse_stream() {
    local expected="$1"
    BODY="$LAST_BODY" PYTHONPATH="${SCRIPT_DIR:-.}/scripts${PYTHONPATH:+:$PYTHONPATH}" python3 - "$expected" <<'PYTHON'
import os, sys
from openai_sse_contract import read_stream
events = read_stream(os.environ["BODY"].rstrip("\n") + "\n\n")
assert events[-1]["text"].strip(), events
speakers = [e for e in events if e["type"] == "transcript.text.segment"]
assert bool(speakers) == (sys.argv[1] == "speakers"), events
PYTHON
}

validate_sse_text() { validate_sse_stream "transcript"; }
validate_sse_json() { validate_sse_stream "transcript"; }
validate_sse_json_no_speakers() { validate_sse_stream "transcript"; }
validate_sse_json_with_speakers() { validate_sse_stream "speakers"; }

validate_json_text_payload() {
    local payload="$1"
    if [ -z "${payload//[[:space:]]/}" ]; then
        printf 'JSON payload is empty\n' >&2
        return 1
    fi

    PAYLOAD_FOR_VALIDATE="$payload" python3 - <<'PY'
import json, os, sys
payload = os.environ.get("PAYLOAD_FOR_VALIDATE", "")
if payload is None or not payload.strip():
    print("JSON payload is empty", file=sys.stderr)
    sys.exit(1)
try:
    data = json.loads(payload)
except Exception as exc:  # noqa: BLE001
    print(f"JSON decode failed: {exc}; payload={payload!r}", file=sys.stderr)
    sys.exit(1)
text = data.get("text")
if not isinstance(text, str) or not text.strip():
    print("Field 'text' missing or empty", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
    return $?
}

validate_model_list() {
    local whisper_expected=""
    local fluid_expected=""
    if declare -p WHISPER_MODELS >/dev/null 2>&1 && [ ${#WHISPER_MODELS[@]} -gt 0 ]; then
        whisper_expected=$(printf '%s\n' "${WHISPER_MODELS[@]}")
    fi
    if declare -p FLUID_MODELS >/dev/null 2>&1 && [ ${#FLUID_MODELS[@]} -gt 0 ]; then
        fluid_expected=$(printf '%s\n' "${FLUID_MODELS[@]}")
    fi
    BODY="$LAST_BODY" WHISPER_EXPECTED="$whisper_expected" FLUID_EXPECTED="$fluid_expected" python3 - <<'PY'
import json, os, sys

body = os.environ.get("BODY", "")
if not body:
    print("Empty body", file=sys.stderr)
    sys.exit(1)

try:
    payload = json.loads(body)
except Exception as exc:  # noqa: BLE001
    print(f"JSON decode failed: {exc}", file=sys.stderr)
    sys.exit(1)

if payload.get("object") != "list":
    print("Root object must be 'list'", file=sys.stderr)
    sys.exit(1)

data = payload.get("data")
if not isinstance(data, list) or not data:
    print("'data' must be a non-empty array", file=sys.stderr)
    sys.exit(1)

whisper_expected = [line.strip() for line in os.environ.get("WHISPER_EXPECTED", "").splitlines() if line.strip()]
fluid_expected = [line.strip() for line in os.environ.get("FLUID_EXPECTED", "").splitlines() if line.strip()]

providers = {entry.get("provider") for entry in data if isinstance(entry, dict)}
if "whisper" not in providers:
    print("Whisper provider missing from model list", file=sys.stderr)
    sys.exit(1)

if fluid_expected and "fluid" not in providers:
    print("Fluid provider missing from model list", file=sys.stderr)
    sys.exit(1)

def ensure_models(expected, provider):
    for model_id in expected:
        if not any(isinstance(entry, dict) and entry.get("id") == model_id and entry.get("provider") == provider for entry in data):
            print(f"Model '{model_id}' for provider '{provider}' not present", file=sys.stderr)
            sys.exit(1)

ensure_models(whisper_expected, "whisper")
ensure_models(fluid_expected, "fluid")

for entry in data:
    if not isinstance(entry, dict):
        print("Model entry is not an object", file=sys.stderr)
        sys.exit(1)
    for key in ("id", "object", "provider", "type"):
        if key not in entry:
            print(f"Model entry missing '{key}'", file=sys.stderr)
            sys.exit(1)
    if entry.get("object") != "model":
        print("Model entry must have object == 'model'", file=sys.stderr)
        sys.exit(1)
    if entry.get("type") != "audio.transcription":
        print("Model entry must have type 'audio.transcription'", file=sys.stderr)
        sys.exit(1)

sys.exit(0)
PY
}

ensure_content_type() {
    local expected="$1"
    local headers="$LAST_HEADERS"
    if [[ $headers != *"Content-Type: ${expected}"* ]]; then
        printf 'Expected Content-Type %s but got:\n%s\n' "$expected" "$headers" >&2
        return 1
    fi
    return 0
}

ensure_not_sse_header() {
    if [[ $LAST_HEADERS == *"text/event-stream"* ]]; then
        printf 'Expected non-SSE response but got text/event-stream\n' >&2
        return 1
    fi
    return 0
}

run_http_test() {
    local name="$1"
    local expected_status="$2"
    local validator="$3"
    shift 3
    local command
    command=$(render_command "$@")
    echo -e "${BLUE}🧪 Testing: $name${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    if ! run_curl_basic "$@"; then
        record_fail "$name" "curl failed: $CURL_ERROR"
        echo ""
        return
    fi
    if [ "$LAST_STATUS" != "$expected_status" ]; then
        record_fail "$name" "Expected HTTP $expected_status, got $LAST_STATUS"
        echo ""
        return
    fi
    if ! $validator; then
        record_fail "$name" "Body validation failed"
        echo "   Response: $LAST_BODY"
        echo ""
        return
    fi
    record_pass "$name"
    echo ""
}

run_http_test_with_headers() {
    local name="$1"
    local expected_status="$2"
    local validator="$3"
    local expected_ct="$4"
    shift 4
    local command
    command=$(render_command "$@")
    echo -e "${BLUE}🧪 Testing: $name${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    if ! run_curl_with_headers "$@"; then
        record_fail "$name" "curl failed: $CURL_ERROR"
        echo ""
        return
    fi
    if [ "$LAST_STATUS" != "$expected_status" ]; then
        record_fail "$name" "Expected HTTP $expected_status, got $LAST_STATUS"
        echo ""
        return
    fi
    if ! ensure_content_type "$expected_ct"; then
        record_fail "$name" "Unexpected Content-Type"
        echo "   Headers: $LAST_HEADERS"
        echo ""
        return
    fi
    if ! $validator; then
        record_fail "$name" "Body validation failed"
        echo "   Response: $LAST_BODY"
        echo ""
        return
    fi
    record_pass "$name"
    echo ""
}

run_sse_test() {
    local name="$1"
    local validator="$2"
    shift 2
    local command
    command=$(render_command "$@")
    echo -e "${PURPLE}🌊 Testing SSE: $name${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    if ! run_curl_with_headers "$@"; then
        record_fail "$name" "curl failed: $CURL_ERROR"
        echo ""
        return
    fi
    if [ "$LAST_STATUS" != "200" ]; then
        record_fail "$name" "Expected HTTP 200, got $LAST_STATUS"
        echo ""
        return
    fi
    if [[ $LAST_HEADERS != *"Content-Type: text/event-stream"* ]]; then
        record_fail "$name" "Missing text/event-stream header"
        echo "   Headers: $LAST_HEADERS"
        echo ""
        return
    fi
    if ! $validator; then
        record_fail "$name" "SSE payload validation failed"
        echo "   Response (first lines):"
        printf '   %s\n' "$(printf '%s' "$LAST_BODY" | head -n 6)"
        echo ""
        return
    fi
    record_pass "$name"
    echo ""
}

run_concurrent_requests_test() {
    local name="$1"
    echo -e "${BLUE}🤝 Testing: $name${NC}"
    if python3 - "$SERVER_URL" "$TEST_AUDIO" "$2" <<'PY'
import http.client
import json
import select
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

origin, audio, model = sys.argv[1:]
url = urlsplit(origin)
connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
endpoint = f"{url.path.rstrip('/')}/v1/audio/transcriptions"
boundary = uuid4().hex
content_type = f"multipart/form-data; boundary={boundary}"
held_id = f"upload-admission-held-{boundary}"
probe_id = f"upload-admission-probe-{boundary}"
end = f"--{boundary}--\r\n".encode()

def field(name, value, extra=""):
    return f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'.encode() + value + b"\r\n"

body = field("file", Path(audio).read_bytes(), '; filename="sample.wav"')
body += field("response_format", b"json")
if model:
    body += field("model", model.encode())
body += end

def probe():
    client = connection(url.hostname, url.port, timeout=5)
    try:
        # Valid multipart framing without an audio file: cheap rejection when idle.
        client.request("POST", endpoint, end, {"Content-Type": content_type, "X-Request-ID": probe_id})
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()

def chunk(data):
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"

def try_overlap():
    held = connection(url.hostname, url.port, timeout=90)
    try:
        held.putrequest("POST", endpoint)
        held.putheader("Content-Type", content_type)
        held.putheader("X-Request-ID", held_id)
        # One complete HTTP chunk, no request terminator.
        held.putheader("Transfer-Encoding", "chunked")
        split = min(32 * 1024, len(body) - 1)
        held.endheaders(chunk(body[:split]))
        peer = held.sock.getpeername()

        # The probe itself briefly reserves the slot. If it gets there first,
        # the held connection returns 429; discard that attempt, never pass it.
        if select.select([held.sock], [], [], 0.1)[0]:
            response = held.getresponse()
            raise AssertionError(f"{held_id}: HTTP {response.status} before probing")
        deadline = time.monotonic() + 10
        while True:
            status, payload = probe()
            if select.select([held.sock], [], [], 0.1 if status != 429 else 0)[0]:
                response = held.getresponse()
                result = json.loads(response.read())
                assert response.status == 429 and result["error"]["code"] == "rate_limit_exceeded", (
                    held_id, response.status, result
                )
                return False
            if status == 429:
                assert payload["error"]["code"] == "rate_limit_exceeded", payload
                break
            assert status == 400, (status, payload)
            assert time.monotonic() < deadline, (
                f"Incomplete upload {held_id} did not exclude {probe_id}; "
                f"peer={peer}, last probe HTTP {status}: {payload}"
            )

        held.send(chunk(body[split:]) + b"0\r\n\r\n")
        response = held.getresponse()
        result = json.loads(response.read())
        assert response.status == 200 and result["text"].strip(), (response.status, result)
        status, payload = probe()
        assert status == 400 and payload["error"]["type"] == "invalid_request_error", (status, payload)
        return True
    finally:
        held.close()

for attempt in range(5):
    if try_overlap():
        break
    print(f"Held upload was rejected by the racing probe (attempt {attempt + 1})")
else:
    raise AssertionError(f"{held_id}: held upload lost all admission attempts")

PY
    then
        record_pass "$name"
    else
        record_fail "$name" "Expected typed HTTP 429 during upload, then a successful transcript and a released slot"
    fi
    echo ""
}

run_models_listing_test() {
    local name="Model catalog"
    echo -e "${BLUE}🧾 Testing: $name${NC}"
    local command
    command=$(render_command -X GET "$SERVER_URL/v1/models")
    echo -e "${YELLOW}Command: $command${NC}"
    if ! run_curl_basic -X GET "$SERVER_URL/v1/models"; then
        record_fail "$name" "curl failed: $CURL_ERROR"
        echo ""
        return
    fi
    if [ "$LAST_STATUS" != "200" ]; then
        record_fail "$name" "Expected HTTP 200, got $LAST_STATUS"
        echo "   Response: $LAST_BODY"
        echo ""
        return
    fi
    if ! validate_model_list; then
        record_fail "$name" "Model listing validation failed"
        echo "   Response: $LAST_BODY"
        echo ""
        return
    fi
    record_pass "$name"
    echo ""
}

check_server_ready() {
    if [ ! -f "$TEST_AUDIO" ]; then
        printf "%b❌ Test audio file '%s' not found!%b\n" "$RED" "$TEST_AUDIO" "$NC"
        printf "%b💡 Download with:%b curl -O https://github.com/openai/whisper/raw/main/tests/jfk.wav\n" "$YELLOW" "$NC"
        exit 1
    fi

    printf "%b🔍 Checking if server is running...%b\n" "$YELLOW" "$NC"
    if ! curl -s --connect-timeout 5 "$SERVER_URL/v1/audio/transcriptions" > /dev/null 2>&1; then
        printf "%b❌ Server is not running on %s%b\n" "$RED" "$SERVER_URL" "$NC"
        printf "%b💡 Start the app first, then run this script again%b\n" "$YELLOW" "$NC"
        exit 1
    fi
    printf "%b✅ Server is responding%b\n\n" "$GREEN" "$NC"
}

print_banner() {
    printf "%b🔧 WhisperServer API Test Suite%b\n" "$BLUE" "$NC"
    printf "%bTesting OpenAI Whisper API compatibility + SSE Streaming%b\n" "$BLUE" "$NC"
    if [ ${#WHISPER_MODELS[@]} -gt 0 ]; then
        printf "%b📦 Whisper models under test: %s%b\n" "$YELLOW" "${WHISPER_MODELS[*]}" "$NC"
    fi
    if [ ${#FLUID_MODELS[@]} -gt 0 ]; then
        printf "%b💧 Fluid models under test: %s%b\n" "$YELLOW" "${FLUID_MODELS[*]}" "$NC"
    fi
    echo ""
}

run_whisper_suite() {
    local CURRENT_MODEL="$1"
    local run_full_suite=0
    local run_concurrency_suite=0

    if should_run_group "whisper"; then
        run_full_suite=1
    fi
    if should_run_group "whisper-concurrency"; then
        run_concurrency_suite=1
    fi
    if [ $run_full_suite -eq 0 ] && [ $run_concurrency_suite -eq 0 ]; then
        return
    fi

    printf "%b==============================%b\n" "$BLUE" "$NC"
    printf "%b🧬 WHISPER MODEL UNDER TEST: %s%b\n" "$BLUE" "$CURRENT_MODEL" "$NC"
    printf "%b==============================%b\n\n" "$BLUE" "$NC"

    if [ $run_full_suite -eq 1 ]; then
        run_http_test "JSON Response" 200 validate_json_text \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "model=$CURRENT_MODEL"

        run_http_test "JSON Response (explicit)" 200 validate_json_text \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=json" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Plain text response" 200 validate_text_plain \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=text" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Language parameter" 200 validate_json_text \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "language=en" \
            -F "response_format=json" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Prompt parameter" 200 validate_json_text \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "prompt=This is a test" \
            -F "response_format=json" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Missing file error" 400 validate_json_error \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Invalid format error" 400 validate_json_error \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=invalid" \
            -F "model=$CURRENT_MODEL"

        run_http_test_with_headers "SRT format" 200 validate_srt_plain "application/x-subrip" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=srt" \
            -F "model=$CURRENT_MODEL"

        run_http_test_with_headers "VTT format" 200 validate_vtt_plain "text/vtt" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=vtt" \
            -F "model=$CURRENT_MODEL"

        run_http_test "Verbose JSON format" 200 validate_verbose_json \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=verbose_json" \
            -F "model=$CURRENT_MODEL"

        run_sse_test "SSE Text" validate_sse_text \
            -H "Accept: text/event-stream" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=text" \
            -F "stream=true" \
            -F "model=$CURRENT_MODEL"

        run_sse_test "SSE JSON" validate_sse_json \
            -H "Accept: text/event-stream" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=json" \
            -F "stream=true" \
            -F "model=$CURRENT_MODEL"

        run_sse_test "SSE without Accept negotiation" validate_sse_text \
            -H "Accept: application/json" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=text" \
            -F "stream=true" \
            -F "model=$CURRENT_MODEL"

        echo -e "${BLUE}🚀 Performance Test${NC}"
        echo -e "${YELLOW}Measuring response time...${NC}"
        local start end duration
        start=$(date +%s.%N)
        if run_curl_basic -X POST "$SERVER_URL/v1/audio/transcriptions" -F "file=@$TEST_AUDIO" -F "response_format=text" -F "model=$CURRENT_MODEL"; then
            end=$(date +%s.%N)
            duration=$(START_TIME="$start" END_TIME="$end" python3 - <<'PY'
import os
start=float(os.environ["START_TIME"])
end=float(os.environ["END_TIME"])
print(f"{end-start:.3f}")
PY
)
            printf "%b✅ Performance test completed in %s seconds%b\n" "$GREEN" "$duration" "$NC"
            printf "%bResponse:%b %s\n" "$GREEN" "$NC" "$LAST_BODY"
        else
            record_fail "Performance Test" "curl failed: $CURL_ERROR"
        fi
        echo ""

        run_http_test_with_headers "JSON headers" 200 validate_json_text "application/json" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=json" \
            -F "model=$CURRENT_MODEL"

        run_http_test_with_headers "Text headers" 200 validate_text_plain "text/plain; charset=utf-8" \
            -X POST "$SERVER_URL/v1/audio/transcriptions" \
            -F "file=@$TEST_AUDIO" \
            -F "response_format=text" \
            -F "model=$CURRENT_MODEL"
    fi

    if [ $run_full_suite -eq 1 ] || [ $run_concurrency_suite -eq 1 ]; then
        run_concurrent_requests_test "Concurrent JSON requests" "$CURRENT_MODEL"
    fi
}

run_fluid_suite() {
    local CURRENT_MODEL="$1"
    printf "%b==============================%b\n" "$BLUE" "$NC"
    printf "%b💧 FLUID MODEL UNDER TEST: %s%b\n" "$BLUE" "$CURRENT_MODEL" "$NC"
    printf "%b==============================%b\n\n" "$BLUE" "$NC"

    run_http_test "Fluid JSON Response" 200 validate_json_text_no_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid JSON (explicit)" 200 validate_json_text_no_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=json" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid text response" 200 validate_text_plain \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=text" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid language parameter" 200 validate_json_text_no_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "language=en" \
        -F "response_format=json" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid rejects unsupported prompt" 400 validate_json_error \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "prompt=This is a test" \
        -F "response_format=json" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid missing file" 400 validate_json_error \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid invalid format" 400 validate_json_error \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=invalid" \
        -F "model=$CURRENT_MODEL"

    run_http_test_with_headers "Fluid SRT format" 200 validate_srt_plain "application/x-subrip" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=srt" \
        -F "model=$CURRENT_MODEL"

    run_http_test_with_headers "Fluid VTT format" 200 validate_vtt_plain "text/vtt" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=vtt" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid Verbose JSON format" 200 validate_verbose_json_no_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=verbose_json" \
        -F "model=$CURRENT_MODEL"

    run_sse_test "Fluid SSE Text" validate_sse_text \
        -H "Accept: text/event-stream" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=text" \
        -F "stream=true" \
        -F "model=$CURRENT_MODEL"

    run_sse_test "Fluid SSE JSON" validate_sse_json_no_speakers \
        -H "Accept: text/event-stream" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=json" \
        -F "stream=true" \
        -F "model=$CURRENT_MODEL"

    run_sse_test "Fluid SSE without Accept negotiation" validate_sse_text \
        -H "Accept: application/json" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=text" \
        -F "stream=true" \
        -F "model=$CURRENT_MODEL"

    run_http_test_with_headers "Fluid JSON headers" 200 validate_json_text_no_speakers "application/json" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=json" \
        -F "model=$CURRENT_MODEL"

    run_http_test "Fluid JSON diarization opt-in" 200 validate_json_text_with_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=json" \
        -F "model=$CURRENT_MODEL" \
        -F "diarize=true"

    run_http_test "Fluid Verbose JSON diarization" 200 validate_verbose_json_with_speakers \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=verbose_json" \
        -F "model=$CURRENT_MODEL" \
        -F "diarize=true"

    run_sse_test "Fluid SSE JSON diarization" validate_sse_json_with_speakers \
        -H "Accept: text/event-stream" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=json" \
        -F "stream=true" \
        -F "model=$CURRENT_MODEL" \
        -F "diarize=true"

    run_http_test_with_headers "Fluid text headers" 200 validate_text_plain "text/plain; charset=utf-8" \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "response_format=text" \
        -F "model=$CURRENT_MODEL"
}

run_negative_tests() {
    printf "%b=== NEGATIVE CASES ===%b\n" "$BLUE" "$NC"
    run_http_test "Unknown model" 404 validate_json_error \
        -X POST "$SERVER_URL/v1/audio/transcriptions" \
        -F "file=@$TEST_AUDIO" \
        -F "model=definitely-not-real"
    echo ""
}

summarize() {
    if [ $TEST_FAILURES -eq 0 ]; then
        printf "%b🏁 Test Suite Complete!%b\n" "$BLUE" "$NC"
        printf "%b🎉 WhisperServer responses validated across providers%b\n" "$GREEN" "$NC"
        exit 0
    else
        printf "%b⚠️  Test suite completed with failures%b\n" "$YELLOW" "$NC"
        exit 1
    fi
}

parse_cli_args "$@"

print_banner
check_server_ready

if should_run_group "models"; then
    run_models_listing_test
fi

if [ ${#FLUID_MODELS[@]} -gt 0 ] && should_run_group "fluid"; then
    for model in "${FLUID_MODELS[@]}"; do
        # Cohere uses a dedicated native test suite.
        case "$model" in
            cohere-transcribe-2.0*) continue ;;
        esac
        run_fluid_suite "$model"
    done
fi

if should_run_group "whisper" || should_run_group "whisper-concurrency"; then
    for model in "${WHISPER_MODELS[@]}"; do
        run_whisper_suite "$model"
    done
fi

if should_run_group "negative"; then
    run_negative_tests
fi

summarize
