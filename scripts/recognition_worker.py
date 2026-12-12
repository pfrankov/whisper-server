"""One recognizer per isolated file or live session, over a private socket."""
import os
from pathlib import Path
import struct
import sys

import numpy as np


class StreamingRecognizer:
    backend = "cpu"

    def __init__(self, directory, language):
        import sherpa_onnx as asr

        self.engine = asr.OnlineRecognizer.from_transducer(
            tokens=str(directory / "tokens.txt"), encoder=str(directory / "encoder.int8.onnx"),
            decoder=str(directory / "decoder.int8.onnx"), joiner=str(directory / "joiner.int8.onnx"),
            num_threads=3, feature_dim=128,
        )
        self.language = language if "multilingual" in directory.name else None
        self.stream = None

    def file(self, samples):
        self.process(samples)
        return self.process(np.empty(0, dtype=np.float32))

    def process(self, samples):
        if self.stream is None:
            self.stream = self.engine.create_stream()
            if self.language:
                self.stream.set_option("language", self.language)
        if samples.size:
            self.stream.accept_waveform(16000, samples)
        else:
            self.stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
            self.stream.input_finished()
        while self.engine.is_ready(self.stream):
            self.engine.decode_stream(self.stream)
        snapshot = self.engine.get_result(self.stream).strip()
        if not samples.size:
            self.stream = None
        return snapshot


class WindowRecognizer:
    """Preview a bounded live utterance once, then replace it with its final decode."""
    def __init__(self, directory, language):
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Nemotron3_5AsrForRNNT

        torch.set_num_threads(4)
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        self.cohere = directory.name.startswith("cohere-")
        self.language = language
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        engine = AutoModelForSpeechSeq2Seq if self.cohere else Nemotron3_5AsrForRNNT
        self.model = engine.from_pretrained(
            directory, dtype=torch.float32, local_files_only=True, use_safetensors=True
        ).to(device).eval()
        self.backend = self.model.device.type
        if self.backend == "cuda" and torch.version.hip:
            self.backend = "rocm"
        self.pending = []
        self.count = 0
        self.committed = ""
        self.preview = None

    def file(self, audio):
        import torch

        if len(audio) < 400 or np.max(np.abs(audio)) < 0.0001:
            return ""
        with torch.inference_mode():
            if self.cohere:
                language = None if self.language == "auto" else self.language
                inputs = self.processor.apply_transcription_request(audio, language=language)
                output = self.model.generate(**inputs.to(self.model.device))
                return self.processor.decode(
                    output.cpu(), skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
                )[0].strip()
            inputs = self.processor(audio, sampling_rate=16000, language=self.language, return_tensors="pt")
            # At 80 ms per encoder step, a 30 s window has at most 376 steps.
            output = self.model.generate(**inputs.to(self.model.device), max_new_tokens=4096)
            return self.processor.batch_decode(output.sequences.cpu(), skip_special_tokens=True)[0].strip()

    def process(self, samples):
        if samples.size:
            self.pending.append(samples)
            self.count += samples.size
        # Commit near a pause or after 12 s of continuous speech.
        pause = 0 < samples.size <= 5120 and self.count >= 4 * 16000 and np.max(np.abs(samples)) < 0.01
        if not samples.size or self.count >= 12 * 16000 or pause:
            final = self.file(np.concatenate(self.pending)) if self.pending else ""
            text = (self.committed + " " + final).strip()
            self.committed = text if samples.size else ""
            self.preview = None
            self.pending = []
            self.count = 0
            return text
        if self.count >= 2 * 16000 and self.preview is None:
            self.preview = self.file(np.concatenate(self.pending))
        return (self.committed + " " + (self.preview or "")).strip()


def reply(text):
    data = text.encode("utf-8")
    if len(data) > 1024 * 1024:
        raise ValueError("Transcript too long")
    sys.stdout.buffer.write(struct.pack("<I", len(data)) + data)
    sys.stdout.buffer.flush()


def main(name, language, mode="check"):
    directory = Path(__file__).with_name(name)
    engine = StreamingRecognizer if "streaming" in name else WindowRecognizer
    recognizer = engine(directory, language)
    if language == "--check":
        return
    reply(recognizer.backend)
    while header := sys.stdin.buffer.read(4):
        size, = struct.unpack("<I", header)
        if size % 4 or size > 4 * 16000 * 30:
            raise ValueError("Invalid PCM size")
        pcm = sys.stdin.buffer.read(size)
        if len(pcm) != size:
            raise ValueError("Truncated PCM")
        frames = np.frombuffer(pcm, dtype="<f4")
        reply(recognizer.file(frames) if mode == "file" else recognizer.process(frames))


if __name__ == "__main__":
    main(*sys.argv[1:])
