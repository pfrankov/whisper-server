# Sources and licensing

TinyASR GPU is distributed under the [Apache License 2.0](LICENSE).
WhisperServer uses a modified native subset of [TinyASR GPU](https://github.com/pfrankov/tinyasr-gpu/tree/e7c26b0dd50bb255ddb0cd7a82a0fe13871da18b).
See [UPSTREAM](UPSTREAM) for the changes and the [project notices](https://github.com/pfrankov/tinyasr-gpu/blob/e7c26b0dd50bb255ddb0cd7a82a0fe13871da18b/NOTICE.md) for the complete upstream distribution.
Third-party models, data and other components retain the terms listed below.

## Recognizer and models

The native engine uses the Zipformer2 and Zapformer checkpoints
from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr/tree/1aeee83863b9fd795a8b994965d379735dfdab67).
The [upstream license](https://github.com/dkaraush/tinyasr/blob/1aeee83863b9fd795a8b994965d379735dfdab67/README.md#license)
covers the library and the files in its models directory under Apache 2.0.

TinyASR was trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3)
by ESPnet ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).
See the dataset card for individual recording credits. [kotib.ai](https://kotib.ai/)
contributed data collection and evaluation for the Uzbek model. Embedded English punctuation uses the Apache-2.0 TinyASR 0.2.0 crate. Upstream uses
[Silero VAD](https://github.com/snakers4/silero-vad) under MIT.

On 2026-12-16 we adapted the [filter bank](https://github.com/dkaraush/tinyasr/blob/fe093cb214523821999dc66caca0a5ba0d87c07e/src/fbank.rs)
for four-frame SIMD processing. The checkpoint parser, language masking,
decoder, position bases and computation graphs draw on the upstream
[model](https://github.com/dkaraush/tinyasr/blob/fe093cb214523821999dc66caca0a5ba0d87c07e/src/model.rs)
and [Zapformer](https://github.com/dkaraush/tinyasr/blob/fe093cb214523821999dc66caca0a5ba0d87c07e/src/zapformer.rs)
implementations, adapted for packed weights, WGSL and WASM. The timestamp calculation also uses the upstream
[frame timing](https://github.com/dkaraush/tinyasr/blob/ded454fb883c967cbb970a866170ada4b7f85fc9/src/text.rs).

The Russian implementation also draws on Pavel Frankov’s
[tinyasr-cuda-ru port](https://github.com/pfrankov/tinyasr-gpu/blob/fe53f0834897ca59267ac3c0936faa53778f04cd/native/NOTICE.md).
WhisperServer bundles the dedicated English checkpoint and the original English/Russian/Ukrainian checkpoint.
Other language and speaker models are optional downloads.

## Word ranking

The language-specific Bloom filters use frequency data from Robyn Speer's
[wordfreq 3.1.1](https://pypi.org/project/wordfreq/3.1.1/). The separate
data files are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
They include data from OpenSubtitles and the freely available SUBTLEX lists
by Marc Brysbaert and colleagues. See [full credits and changes](ranking/README.md).

We fitted the comparison coefficients on alternative readings of the
Russian, English and Ukrainian training splits of [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data),
[Conneau et al., 2022](https://arxiv.org/abs/2205.12446), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The decoder uses
four rounded coefficients. No training audio or transcript is bundled.

## Speaker models

WhisperServer downloads the following checkpoints for speaker analysis.
The Rust and WGSL code implements the inference graphs directly.

- Voice activity and local speaker tracks use the MIT-licensed
  [ONNX Community export](https://huggingface.co/onnx-community/pyannote-segmentation-3.0/tree/733a93b6473d019a773298e08cefa686894b1854/onnx)
  of [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0)
  by Hervé Bredin and contributors. The file is `onnx/model.onnx`, 5,986,908 bytes.
- Speaker embeddings use [TitaNet-S Optimized and Tuned](https://huggingface.co/notaneimu/titanet-s-optimized-onnx/tree/283246c06875a204ea6cc47d39576a4c090bbe75),
  `titanet-s-tuned.onnx`, 23,844,247 bytes. ONNX rewrites and fine-tuning
  copyright 2026 notaneimu. Derived from [NVIDIA NeMo TitaNet-S 1.19.0](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/titanet_small),
  copyright NVIDIA Corporation and contributors. See the export's
  [NOTICE](https://huggingface.co/notaneimu/titanet-s-optimized-onnx/blob/283246c06875a204ea6cc47d39576a4c090bbe75/NOTICE)
  and [Apache License 2.0](https://huggingface.co/notaneimu/titanet-s-optimized-onnx/blob/283246c06875a204ea6cc47d39576a4c090bbe75/LICENSE).
