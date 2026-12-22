"""Guard the two native time and WER columns against the underlying runs."""
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TinyASRBenchmarkTests(unittest.TestCase):
    def test_matched_hours(self):
        with (ROOT / "docs/tinyasr-runs.csv").open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        # The CLI verifies the warm-up internally and exports exactly three measured calls.
        self.assertEqual(len(rows), 24)
        profiles = ("tinyasr-fast", "tinyasr")
        devices = {"metal": "MacBook Pro · M4 Pro · Metal", "cuda": "RTX 4090 · CUDA"}
        groups = defaultdict(list)
        for row in rows:
            groups[(row["language"], row["backend"], row["model"])].append(row)
            for field in ("wav_sha256", "pcm_sha256", "reference_sha256", "transcript_sha256"):
                self.assertTrue(re.fullmatch("[a-f0-9]{64}", row[field]))
            self.assertEqual(int(row["duration_s"]), 3600)
            self.assertEqual(row["wer"], f"{100 * int(row['edits']) / int(row['words']):.2f}")
            self.assertAlmostEqual(float(row["realtime_x"]), 3_600_000 / float(row["ms"]), delta=0.001)
        for lang in ("en", "ru"):
            for field in ("words", "reference_sha256", "wav_sha256", "pcm_sha256"):
                self.assertEqual(len({r[field] for r in rows if r["language"] == lang}), 1)
            for backend, label in devices.items():
                times = {m: median(float(r["ms"]) for r in groups[(lang, backend, m)])
                         for m in profiles}
                errors = {m: int(groups[(lang, backend, m)][0]["edits"]) for m in profiles}
                cells = [label]
                for model in profiles:
                    series = groups[(lang, backend, model)]
                    self.assertEqual([r["run"] for r in series], ["1", "2", "3"])
                    self.assertEqual(len({(r["transcript_sha256"], r["edits"]) for r in series}), 1)
                    ms = times[model]
                    sec = ms / 1000
                    elapsed = f"{ms:.0f} ms" if ms < 1000 else f"{sec:.{3 if sec < 10 else 2}f} s"
                    speed, wer = f"{3_600_000/ms:,.0f}×", f"{series[0]['wer']}%"
                    if ms == min(times.values()):
                        elapsed, speed = f"**{elapsed}**", f"**{speed}**"
                    if errors[model] == min(errors.values()):
                        wer = f"**{wer}**"
                    cells.append(f"{elapsed} · {speed} · {wer}")
                if lang == "en":
                    self.assertIn("| " + " | ".join(cells) + " |", readme)


if __name__ == "__main__":
    unittest.main()
