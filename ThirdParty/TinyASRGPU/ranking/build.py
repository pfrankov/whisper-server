# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["wordfreq==3.1.1"]
# ///
"""Reproduce the small per-language Bloom filters used by both passes."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path

from wordfreq import get_frequency_dict

SIZES = {"de": 640, "en": 320, "fr": 320, "ru": 960, "uk": 640}
PROBES = 10
NOTICE = b"""TinyASR word membership table v2
Bloom filter derived from Robyn Speer's wordfreq 3.1.1.
https://pypi.org/project/wordfreq/3.1.1/
CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/
Includes data from OpenSubtitles, Google Books, Leeds Internet Corpus,
Wikipedia, ParaCrawl and freely available SUBTLEX by Marc Brysbaert et al.
Full credits and changes: https://github.com/pfrankov/tinyasr-gpu/blob/main/ranking/README.md
"""
MASK = 0xffffffff


def fingerprint(word):
    h = 2166136261
    for c in word:
        h = ((h ^ ord(c)) * 16777619) & MASK
    h = ((h ^ (h >> 16)) * 0x7feb352d) & MASK
    h = ((h ^ (h >> 15)) * 0x846ca68b) & MASK
    return h ^ (h >> 16)


def build(language, kib):
    # wordfreq returns decreasing frequency, with deterministic order within ties.
    words = (w for w in get_frequency_dict(language) if len(w) >= 3 and w.isalpha() and w.islower())
    bits = bytearray(kib * 1024)
    # Sixteen bits per entry reduce spurious hits on local token changes.
    for word in islice(words, len(bits) // 2):
        h = fingerprint(word)
        step = (h >> 16) | 1
        for _ in range(PROBES):
            bit = h % (len(bits) * 8)
            bits[bit >> 3] |= 1 << (bit & 7)
            h = (h + step) & MASK
    return NOTICE.ljust(512, b"\0") + bits


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for code, size in SIZES.items():
        data = build(code, size)
        (args.out / (code + ".bin")).write_bytes(data)
        print(code, len(data), hashlib.sha256(data).hexdigest(), flush=True)
