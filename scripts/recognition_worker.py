"""One CPU recognizer per isolated file or live session, over a private socket."""
from pathlib import Path
import struct
import sys

import numpy as np
import sherpa_onnx as asr


def reply(text):
    data = text.encode("utf-8")
    if len(data) > 1024 * 1024:
        raise ValueError("Transcript too long")
    sys.stdout.buffer.write(struct.pack("<I", len(data)) + data)
    sys.stdout.buffer.flush()


def main(name, language):
    directory = Path(__file__).with_name(name)
    recognizer = asr.OnlineRecognizer.from_transducer(
        tokens=str(directory / "tokens.txt"), encoder=str(directory / "encoder.int8.onnx"),
        decoder=str(directory / "decoder.int8.onnx"), joiner=str(directory / "joiner.int8.onnx"),
        num_threads=3, feature_dim=128,
    )
    if language == "--check":
        return
    reply("")
    stream = None
    while header := sys.stdin.buffer.read(4):
        size, = struct.unpack("<I", header)
        if size % 4 or size > 4 * 16000 * 30:
            raise ValueError("Invalid PCM size")
        pcm = sys.stdin.buffer.read(size)
        if len(pcm) != size:
            raise ValueError("Truncated PCM")
        if stream is None:
            stream = recognizer.create_stream()
            if "multilingual" in name:
                stream.set_option("language", language)
        if size:
            stream.accept_waveform(16000, np.frombuffer(pcm, dtype="<f4"))
        else:
            # Flush the final recognition window, then start a fresh utterance.
            stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
            stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        reply(recognizer.get_result(stream).strip())
        if not size:
            stream = None


if __name__ == "__main__":
    main(*sys.argv[1:])
