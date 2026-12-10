"""Portable checks of the SSE assertions shared by the SDK and model smoke tests."""
import json
import unittest

from openai_sse_contract import assert_transcript, read_stream


def sse(*events):
    return "".join(f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events)


class OpenAISSEContractTests(unittest.TestCase):
    def test_deltas_preserve_spaces_and_unicode(self):
        body = sse(
            {"type": "transcript.text.delta", "delta": "Привет"},
            {"type": "transcript.text.delta", "delta": " мир"},
            {"type": "transcript.text.done", "text": "Привет мир"},
        )
        events = assert_transcript(body, lambda text: self.assertEqual(text, "Привет мир"), minimum_deltas=2)
        self.assertEqual([event["delta"] for event in events[:-1]], ["Привет", " мир"])

    def test_segments_do_not_depend_on_deltas(self):
        events = read_stream(sse(
            {"type": "transcript.text.segment", "id": "seg_0", "speaker": "A", "start": 0, "end": 1, "text": "Hi"},
            {"type": "transcript.text.done", "text": "Hi"},
        ))
        self.assertEqual(events[0]["speaker"], "A")

    def test_empty_success_and_typed_failure_are_distinct(self):
        done = {"type": "transcript.text.done", "text": ""}
        error = {"type": "error", "error": {
            "message": "Transcription failed", "type": "server_error", "code": "recognition_failed", "param": None,
        }}
        self.assertEqual(read_stream(sse(done)), [done])
        self.assertEqual(read_stream(sse(error), success=False), [error])
        with self.assertRaises(AssertionError):
            read_stream(sse(error))

    def test_rejects_truncation_duplicate_terminal_and_events_after_terminal(self):
        delta = {"type": "transcript.text.delta", "delta": "Hi"}
        done = {"type": "transcript.text.done", "text": "Hi"}
        for body in (sse(delta), sse(done).rstrip(), sse(done, done), sse(done, delta)):
            with self.subTest(body=body), self.assertRaises(AssertionError):
                read_stream(body)
