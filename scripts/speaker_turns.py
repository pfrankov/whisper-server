"""Return chronological speaker turns for one 16 kHz mono float32 recording."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import sherpa_onnx as asr


def model(name, digest):
    path = Path(__file__).with_name(name)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected model checksum: {name}")
    return str(path)


def main():
    segmentation = model("segmentation.onnx", "8249e2e323f8fb0566a387d94b40a73d0b75d54ee60d02dcd729a56a5ba8ecea")
    embedding = model("embedding.onnx", "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498")
    config = asr.OfflineSpeakerDiarizationConfig(
        segmentation=asr.OfflineSpeakerSegmentationModelConfig(
            pyannote=asr.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation),
            num_threads=2,
        ),
        embedding=asr.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=2),
        clustering=asr.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError("Invalid diarization configuration")
    recognizer = asr.OfflineSpeakerDiarization(config)
    if sys.argv[1:] == ["--check"]:
        return
    samples = np.fromfile(sys.stdin.buffer, dtype="<f4", count=16_000 * 7200 + 1)
    if not 0 < len(samples) <= 16_000 * 7200:
        raise ValueError("Invalid audio length")
    turns = recognizer.process(samples).sort_by_start_time()
    json.dump([dict(start=t.start, end=t.end, speaker=t.speaker) for t in turns], sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
