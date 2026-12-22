#!/usr/bin/env python3
"""Generate the self-contained WhisperServer client contracts."""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "api" if "__file__" in globals() else Path("docs/api")
META = "https://json-schema.org/draft/2020-12/schema"

def typ(t, **kw): return {"type": t, **kw}
def token(*values): return {"type": "string", "enum": list(values)}
def lit(value): return {"type": "string" if isinstance(value, str) else "integer", "const": value}
def array(items): return typ("array", items=items)
def ref(name): return {"$ref": "#/$defs/" + name}
def obj(props, required=(), **kw):
    return typ("object", properties=props, **({"required": list(required)} if required else {}), **kw)
def union(*names): return {"oneOf": [ref(n) for n in names]}
def event(name, props, required=None):
    return obj({"type": lit(name), **props}, ("type", *(props if required is None else required)))
def description(schema, value): return {**schema, "description": value}
def replace_refs(value):
    if isinstance(value, dict):
        return {k: (v.replace("#/$defs/", "#/components/schemas/") if k == "$ref" else replace_refs(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_refs(v) for v in value]
    return value

S, B, I, N = typ("string"), typ("boolean"), typ("integer"), typ("number", minimum=0)
ID = typ("string", minLength=1)
MODE = token("batch", "file_stream", "live")
FMT = token("json", "text", "srt", "vtt", "verbose_json", "diarized_json")
LABEL_STATUS = token("available", "empty_transcript", "unavailable")
OUTCOME = token("final", "incremental")
PARAMS = {"model": ID, "mode": MODE, "language": ID, "diarize": B}
MODEL_DEFAULTS = {"batch": ID, "file_stream": ID, "live": ID}
CAPS = {
    "file_formats": array(FMT), "stream_formats": array(FMT), "stream_output": OUTCOME,
    "diarization_formats": array(FMT), "stream_diarization_formats": array(FMT),
    "stream_output_with_diarization": OUTCOME, "language_policy": token("fixed", "automatic", "selectable"),
    "language_codes": array(S), "allows_prompt": B, "live_audio": B, "live_diarization": B,
}
DEVICE = {
    "device": token("cpu", "gpu"),
    "backend": token("cpu", "metal", "mps", "cuda", "rocm", "vulkan"),
}
MODEL = {
    **DEVICE,
    "id": ID, "object": lit("model"), "created": typ("integer", minimum=0), "owned_by": S,
    "provider": ID, "name": S, "type": lit("audio.transcription"), "aliases": array(S),
    "supports_streaming": B, "supports_live_streaming": B, "capabilities": ref("ModelCapabilities"), "default": B,
}
TIMED = {"start": N, "end": N, "text": S}
D = {
    "ErrorDetail": obj({"message": S, "type": S, "code": typ(["string", "null"]),
                        "param": typ(["string", "null"])}, ("message", "type", "code", "param")),
    "APIError": obj({"error": ref("ErrorDetail")}, ("error",)),
    "TranscriptionStreamError": event("error", {"error": ref("ErrorDetail")}),
    "TranscriptionTextDelta": event("transcript.text.delta", {"delta": S, "segment_id": ID}, ("delta",)),
    "TranscriptionTextDone": event("transcript.text.done", {
        "text": S, "speaker_segments_status": LABEL_STATUS,
    }, ("text",)),
    "TranscriptionTextSegment": event("transcript.text.segment", {"id": ID, "speaker": ID, **TIMED}),
    "Segment": obj({**TIMED, "id": typ(["integer", "string"])}, TIMED),
    "SpeakerSegment": obj({**TIMED, "speaker": ID}, (*TIMED, "speaker")),
    "Transcription": obj({"text": S, "speaker_segments": array(ref("SpeakerSegment")),
                          "speaker_segments_status": LABEL_STATUS}, ("text",)),
    "Word": obj({"start": N, "end": N, "word": S}, ("start", "end", "word")),
    "VerboseTranscription": obj({
        "words": array(ref("Word")),
        "text": S, "task": S, "language": S, "duration": N, "segments": array(ref("Segment")),
        "speaker_segments": array(ref("SpeakerSegment")), "speaker_segments_status": LABEL_STATUS,
    }, ("text", "segments")),
    "DiarizedTranscription": obj({"task": lit("transcribe"), "duration": N, "text": S,
                    "segments": array(ref("TranscriptionTextSegment")),
                    "speaker_segments_status": LABEL_STATUS}, ("task", "duration", "text", "segments")),
    "Models": obj({"object": lit("list"), "data": array(ref("Model")),
                   "defaults": ref("ModelDefaults"),
                   "stream_event_formats": array(token("openai"))}, ("object", "data", "defaults", "stream_event_formats")),
    "Model": obj(MODEL, (k for k in MODEL if k not in ("aliases", "default", *DEVICE))),
    "ModelDefaults": obj(MODEL_DEFAULTS, ("live",)),
    "ModelCapabilities": obj(CAPS, (k for k in CAPS if k not in ("stream_output_with_diarization", "language_codes"))),
    "ModelStatus": obj({"model": ID, "mode": MODE, "availability": token("local", "missing"),
                        "resident": B, **DEVICE}, ("model", "mode", "availability")),
}
SSE_TYPES = ("TranscriptionTextDelta", "TranscriptionTextSegment", "TranscriptionTextDone", "TranscriptionStreamError")
D["TranscriptionSSEEvent"] = union(*SSE_TYPES)
D["LegacyLiveFinish"] = event("finish", {})
D["LegacyLiveReady"] = event("ready", {"sample_rate": lit(16000), "encoding": lit("pcm_s16le"), "channels": lit(1)})
D["LegacyLiveWord"] = obj({**TIMED, "join": B}, TIMED)
D["LegacyLivePartial"] = event("partial", {"open": array(ref("LegacyLiveWord")), "tail": array(ref("LegacyLiveWord"))})
D["LegacyLiveCommit"] = event("commit", {"words": array(ref("LegacyLiveWord"))})
D["LegacyLiveSnapshot"] = event("snapshot", {"text": S})
D["LegacyLiveLanguage"] = event("language", {"lang": S})
D["LegacyLiveEOU"] = event("eou", {"at": N, "p": typ("number", minimum=0, maximum=1)})
D["LegacyLiveSpeakers"] = event("speakers", {
    "from": typ("integer", minimum=0), "segments": array(ref("TranscriptionTextSegment")), "final": B,
})
D["LegacyLiveDelta"] = union("LegacyLivePartial", "LegacyLiveCommit", "LegacyLiveSnapshot", "LegacyLiveLanguage",
                             "LegacyLiveEOU", "LegacyLiveSpeakers")
D["LegacyLiveTranscript"] = event("transcript", {"events": array(ref("LegacyLiveDelta"))})
D["LegacyLiveEnd"] = event("end", {})
D["LegacyLiveError"] = event("error", {"code": S})
D["LegacyLiveServerEvent"] = union("LegacyLiveReady", "LegacyLiveTranscript", "LegacyLiveEnd", "LegacyLiveError")
FORM = obj({
    "file": typ("string", format="binary"),
    "model": description(ID, "Use a local ID from GET /v1/models. Choose tinyasr for quality or tinyasr-fast for one-pass file recognition. Omit model to use the local selection."),
    "language": description(S, "Language hint when supported, e.g. en. Some local models auto-detect."),
    "prompt": description(S, "Whisper context or newline-separated TinyASR spelling hints when allows_prompt is true."),
    "response_format": {**FMT, "default": "json"},
    "stream": typ("boolean", default=False),
    "diarize": description(B, "WhisperServer extension. Prefer response_format=diarized_json for OpenAI clients."),
    "temperature": {"type": "number", "enum": [0]},
    "chunking_strategy": token("auto"),
    "known_speaker_names[]": typ("array", items=ID, minItems=1, maxItems=4, uniqueItems=True),
    "known_speaker_references[]": typ("array", items=typ("string", format="uri"), minItems=1, maxItems=4),
    "keywords[]": typ("array", items=ID, maxItems=512),
    "languages[]": typ("array", items=ID, minItems=1, maxItems=94),
    "timestamp_granularities[]": typ("array", items=token("segment", "word"), maxItems=2, uniqueItems=True),
}, ("file",))
D["CreateTranscription"] = FORM

def content(schema, mime="application/json"):
    return {mime: {"schema": schema}}
def reply(desc, schema=None, mime="application/json"):
    return {"description": desc, **({"content": content(schema, mime)} if schema is not None else {})}
def err(desc):
    return reply(desc, ref("APIError"))
def param(name, schema, required=False):
    return {"name": name, "in": "query", "required": required, "schema": schema}
def payload(schema, mime="application/json"):
    return {"required": True, "content": content(schema, mime)}
BASE = "/v1/audio/transcriptions"
PATHS = {
    BASE: {"post": {
        "operationId": "createTranscription",
        "summary": "Transcribe an uploaded audio file",
        "description": ("OpenAI-style file endpoint for local models. Multipart body limit: 128 MiB. "
                        "The shared PCM converter accepts up to two hours; model-specific limits may be lower. "
                        "Only one file transcription can run at a time."),
        "requestBody": payload(ref("CreateTranscription"), "multipart/form-data"),
        "responses": {"200": {
            "description": "The body format depends on stream and response_format. SSE data records are JSON.",
            "content": {
                **content({"anyOf": [ref("Transcription"), ref("VerboseTranscription"), ref("DiarizedTranscription")]}),
                **content(S, "text/plain"), **content(S, "application/x-subrip"), **content(S, "text/vtt"),
                "text/event-stream": {"schema": S, "x-sse-event-schema": ref("TranscriptionSSEEvent")},
            },
        }, "408": err("Multipart upload did not finish within 120 seconds"),
           "413": err("Multipart body exceeds the upload limit"),
           "429": err("Another file transcription is in progress"),
           "default": err("Transcription request was rejected or failed to start")},
    }},
    "/v1/models": {"get": {"operationId": "listModels", "summary": "List local ASR models and their capabilities",
                            "responses": {"200": reply("Local model catalog", ref("Models"))}}},
    BASE + "/status": {"get": {
        "operationId": "getTranscriptionModelStatus",
        "description": "WhisperServer extension. Checks local assets for a model, language and mode. Never downloads.",
        "parameters": [param(k, s) for k, s in PARAMS.items()],
        "responses": {"200": reply("Current local model status", ref("ModelStatus")), "default": err("Status request was rejected")},
    }},
    BASE + "/live": {"get": {
        "operationId": "upgradeNativeTranscription",
        "description": "Native WhisperServer WebSocket extension. After ready, send binary 16 kHz mono signed PCM16LE and a JSON finish event to finalize.",
        "parameters": [param("model", ID), param("language", S),
                       param("diarize", description(B, "TinyASR only. Replace speaker segments starting at the supplied from index.")),
                       param("response_format", token("json", "diarized_json"))],
        "responses": {"101": reply("Upgrade to the native WebSocket"), "default": reply("Upgrade was rejected")},
        "x-websocket": {"clientEvents": ref("LegacyLiveFinish"), "serverEvents": ref("LegacyLiveServerEvent")},
    }},
}

# Realtime is a bounded subset, not the native 16 kHz WhisperServer socket.
EVENT_ID = {"event_id": ID}
D["RealtimePCM"] = obj({"type": lit("audio/pcm"), "rate": lit(24000)}, ("type", "rate"))
D["RealtimeTranscriptionConfig"] = obj({"model": ID, "language": ID}, ("model",))
D["RealtimePCMOption"] = obj({"type": lit("audio/pcm"), "rate": lit(24000)}, ("type",), additionalProperties=False)
D["RealtimeAudioInput"] = obj({
    "format": ref("RealtimePCM"), "transcription": ref("RealtimeTranscriptionConfig"),
    "turn_detection": typ("null"), "noise_reduction": typ("null"),
}, ("format", "transcription", "turn_detection", "noise_reduction"))
D["RealtimeAudioInputOptions"] = obj({
    "format": ref("RealtimePCMOption"),
    "transcription": obj({"model": ID, "language": ID}, ("model",), additionalProperties=False),
    "turn_detection": typ("null"), "noise_reduction": typ("null"),
}, ("transcription",), additionalProperties=False)
D["RealtimeAudio"] = obj({"input": ref("RealtimeAudioInput")}, ("input",))
D["RealtimeSessionConfig"] = obj({
    "type": lit("transcription"),
    "audio": obj({"input": ref("RealtimeAudioInputOptions")}, ("input",), additionalProperties=False),
}, ("type", "audio"), additionalProperties=False)
D["RealtimeSession"] = obj({
    "id": ID, "object": lit("realtime.session"), "type": lit("transcription"), "audio": ref("RealtimeAudio"),
}, ("id", "type", "object", "audio"))
D["RealtimeSessionUpdate"] = event(
    "session.update", {"session": ref("RealtimeSessionConfig"), **EVENT_ID}, ("session",))
D["RealtimeAudioAppend"] = event(
    "input_audio_buffer.append",
    {"audio": typ("string", minLength=4, maxLength=32000, contentEncoding="base64"), **EVENT_ID}, ("audio",))
D["RealtimeAudioCommit"] = event("input_audio_buffer.commit", EVENT_ID, ())
D["RealtimeSessionCreated"] = event("session.created", {"session": ref("RealtimeSession"), **EVENT_ID})
D["RealtimeSessionUpdated"] = event("session.updated", {"session": ref("RealtimeSession"), **EVENT_ID})
D["RealtimeAudioCommitted"] = event("input_audio_buffer.committed", {
    "item_id": ID, "previous_item_id": typ("null"), **EVENT_ID,
})
D["RealtimeItem"] = obj({
    "id": ID, "type": lit("message"), "object": lit("realtime.item"), "role": lit("user"),
    "status": lit("completed"), "content": array(obj({"type": lit("input_audio")}, ("type",))),
}, ("id", "type", "object", "role", "status", "content"))
D["RealtimeItemAdded"] = event("conversation.item.added", {
    "item": ref("RealtimeItem"), "previous_item_id": typ("null"), **EVENT_ID,
})
RTC = {"item_id": ID, "content_index": lit(0), **EVENT_ID}
D["RealtimeErrorDetail"] = obj({"type": S, "code": typ(["string", "null"]), "message": S,
    "param": typ(["string", "null"]), "event_id": typ(["string", "null"])}, ("type", "message"))
D["RealtimeTranscriptionCompleted"] = event(
    "conversation.item.input_audio_transcription.completed", {**RTC, "transcript": S,
        "usage": obj({"type": lit("duration"), "seconds": N}, ("type", "seconds"))})
D["RealtimeTranscriptionFailed"] = event(
    "conversation.item.input_audio_transcription.failed", {**RTC, "error": ref("RealtimeErrorDetail")})
D["RealtimeError"] = event("error", {"error": ref("RealtimeErrorDetail"), **EVENT_ID})
D["RealtimeClientEvent"] = union("RealtimeSessionUpdate", "RealtimeAudioAppend", "RealtimeAudioCommit")
D["RealtimeServerEvent"] = union(
    "RealtimeSessionCreated", "RealtimeSessionUpdated", "RealtimeAudioCommitted", "RealtimeItemAdded",
    "RealtimeTranscriptionCompleted", "RealtimeTranscriptionFailed", "RealtimeError",
)
PATHS["/v1/realtime"] = {"get": {
    "operationId": "upgradeRealtimeTranscription",
    "description": "OpenAI Realtime subset: one manually committed 24 kHz mono PCM16LE turn via JSON frames. "
        "Send 1–12,000 samples per append, and commit 100 ms to 120 s total. "
        "Final-only transcription; no server VAD, WebRTC, conversation or audio output.",
    "parameters": [param("intent", lit("transcription"), True)],
    "responses": {"101": reply("Upgrade to the Realtime transcription socket"),
                  "default": reply("Realtime upgrade was rejected")},
    "x-websocket": {"clientEvents": ref("RealtimeClientEvent"), "serverEvents": ref("RealtimeServerEvent")},
}}

def build():
    media = {
        "openapi": "3.1.1",
        "info": {"title": "WhisperServer Transcription API", "version": "1.1.0",
                 "description": "Local transcription HTTP endpoints and supported WebSocket subsets."},
        "servers": [{"url": "http://localhost:12017"}],
        "security": [{}, {"bearerAuth": []}],
        "paths": PATHS,
        "components": {"schemas": D, "securitySchemes": {"bearerAuth": {
            "type": "http", "scheme": "bearer",
            "description": "Required for LAN when Require API Key is enabled. Loopback does not require a key.",
        }}},
    }
    whole = {"$schema": META, "title": "WhisperServer transcription stream event",
             "description": "A decoded SSE data message. WebSocket directions are named definitions in $defs.",
             "$ref": "#/$defs/TranscriptionSSEEvent", "$defs": D}
    return {"whisper-server.openapi.json": replace_refs(media), "whisper-server-events.schema.json": whole}

def verify(built):
    from jsonschema import Draft202012Validator

    def refs(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "$ref":
                    yield v
                else:
                    yield from refs(v)
        elif isinstance(x, list):
            for v in x:
                yield from refs(v)

    for name, artifact in built.items():
        for pointer in refs(artifact):
            if not pointer.startswith("#/"):
                raise ValueError(f"{name}: remote or invalid ref {pointer}")
            node = artifact
            for key in pointer[2:].split("/"):
                node = node[key.replace("~1", "/").replace("~0", "~")]

    file_schema = built["whisper-server-events.schema.json"]
    Draft202012Validator.check_schema(file_schema)
    def validates(definition, good, bad):
        validator = Draft202012Validator({**file_schema, "$ref": "#/$defs/" + definition})
        for instance in good:
            validator.validate(instance)
        for instance in bad:
            if validator.is_valid(instance):
                raise ValueError(f"{definition}: accepted invalid example {instance!r}")

    err = {"message": "Audio could not be decoded", "type": "invalid_request_error", "code": "invalid_audio", "param": None}
    seg = {"type": "transcript.text.segment", "id": "seg_1", "start": 0.1, "end": 0.9, "text": "Hi.", "speaker": "A"}
    validates("TranscriptionSSEEvent", [
        {"type": "transcript.text.delta", "delta": " Hi"},
        {"type": "transcript.text.done", "text": ""},
        {"type": "transcript.text.done", "text": "Hi.", "speaker_segments_status": "unavailable"},
        {"type": "error", "error": err}, seg,
    ], [{"type": "ready"}, {"type": "transcript.text.delta", "text": "Hi."},
        {"type": "transcript.text.segment", "id": "seg_1", "start": 0, "end": 1, "text": "Hi."}])
    validates("DiarizedTranscription", [{"task": "transcribe", "duration": 1, "segments": [seg], "text": "Hi."}],
              [{"task": "transcribe", "duration": 1, "text": "Hi."}])
    validates("LegacyLiveServerEvent", [
        {"type": "ready", "sample_rate": 16000, "encoding": "pcm_s16le", "channels": 1},
        {"type": "transcript", "events": [{"type": "snapshot", "text": "Hi"}]},
        {"type": "transcript", "events": [{"type": "speakers", "from": 0, "segments": [seg], "final": True}]},
    ], [{"type": "ready", "sample_rate": 24000, "encoding": "pcm_s16le", "channels": 1},
        {"type": "transcript", "events": [{"type": "speakers", "from": -1, "segments": [], "final": False}]}])
    validates("RealtimeClientEvent", [{"type": "input_audio_buffer.commit"},
                                      {"type": "input_audio_buffer.append", "event_id": "c1", "audio": "AAA="}],
              [{"type": "input_audio_buffer.append"}, {"type": "finish"}])
    validates("RealtimeServerEvent", [{
        "type": "conversation.item.input_audio_transcription.completed", "event_id": "e1",
        "item_id": "i1", "content_index": 0, "transcript": "Hi.", "usage": {"type": "duration", "seconds": 1.1},
    }], [{"type": "conversation.item.input_audio_transcription.completed", "event_id": "e1", "item_id": "i1",
          "content_index": 0, "text": "Hi.", "usage": {"type": "duration", "seconds": 1.1}}])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify committed files are up to date.")
    parser.add_argument("--validate", action="store_true", help="Validate schemas and examples with jsonschema.")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate without writing.")
    args = parser.parse_args()
    artifacts = build()
    if args.validate:
        verify(artifacts)
    if args.dry_run:
        return
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, document in artifacts.items():
        path = OUT / name
        expected = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise SystemExit(f"{path}: regenerate with python3 scripts/generate_asr_api_schema.py")
        else:
            path.write_text(expected, encoding="utf-8")

if __name__ == "__main__":
    main()
