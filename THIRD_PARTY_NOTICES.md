# Third-party notices

video-glance itself is MIT-licensed (see `LICENSE`). It contains code adapted from the projects below, and it uses other
software and model weights that are **not** part of this repository.

## Code included in this repository

### EfficientAT (`src/video_glance/_efficientat/`)

Copied from <https://github.com/fschmid56/EfficientAT> at commit `a425fdc` (files `models/mn/model.py`, `block_types.py`,
`attention_pooling.py`, `utils.py`), with small changes (relative imports, `layers.py` replacing torchvision and the
repository's helper module, no printing). MIT License, Copyright (c) 2022 Florian Schmid; the full text is in
`src/video_glance/_efficientat/LICENSE`.

Paper: Schmid, Koutini, Widmer, "Efficient Large-scale Audio Tagging via Transformer-to-CNN Knowledge Distillation",
ICASSP 2023.

### torchvision MobileNetV3 (inside EfficientAT's `model.py`)

EfficientAT's `model.py` is an adapted version of torchvision's MobileNetV3 implementation
(<https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py>), and `layers.py` reproduces the behaviour of
`torchvision.ops.misc.ConvNormActivation`. torchvision is distributed under the BSD 3-Clause License:

```
BSD 3-Clause License

Copyright (c) Soumith Chintala 2016, 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### TensorFlow models (`make_divisible` in EfficientAT's `utils.py`)

`make_divisible` is, as its docstring says, taken from the TensorFlow models repository
(<https://github.com/tensorflow/models>, MobileNet in `research/slim/nets/mobilenet/mobilenet.py`), Apache License 2.0
(<https://www.apache.org/licenses/LICENSE-2.0>).

### Mel spectrogram (`sounds.py`, `_mel`)

A from-scratch reimplementation (NumPy and PyTorch) of the Kaldi-style filter bank that EfficientAT computes with
`torchaudio.compliance.kaldi.fbank`, so that torchaudio need not be installed. No torchaudio code is included.

## Model weights (downloaded on first use, never redistributed here)

| Weights | Used for | Where they come from | License as published |
|---|---|---|---|
| `mn10_as_mAP_471.pt` (EfficientAT, ~20 MB) | music detection | Release `v0.0.1` of <https://github.com/fschmid56/EfficientAT>, checked against SHA-256 `0bd7dc24...368a4e` | The repository is MIT. The release page states no separate license for the weights. They were initialised from an ImageNet-trained MobileNet and trained on AudioSet (see below). |
| Whisper `small`, converted for CTranslate2 (`Systran/faster-whisper-small`) | speech to text | Hugging Face Hub, fetched by `faster-whisper` | MIT (OpenAI Whisper weights and the conversion's model card) |

Data behind the sound model: **AudioSet** annotations are CC BY 4.0 and its ontology CC BY-SA 4.0 (Gemmeke et al., ICASSP
2017); the audio of AudioSet comes from YouTube videos under their own licenses, and is not contained in the weights.
The ImageNet initialisation comes from a dataset whose terms of access are, as I understand them, limited to
non-commercial research and education (I could not re-check the terms page when writing this); whether that carries over
to weights trained from it is not settled. This repository does not include the weights, so its
MIT license is not affected, but **if you use the music detection commercially, check this yourself** (or run with
`--no-sounds`, which never loads these weights).

## Python dependencies (installed by pip, not included)

| Package | License | Needed for |
|---|---|---|
| numpy | BSD-3-Clause | everything |
| Pillow | MIT-CMU (HPND) | contact sheets |
| faster-whisper | MIT | speech to text |
| ctranslate2, PyAV (`av`), tokenizers, onnxruntime, huggingface-hub (and its own dependencies, e.g. tqdm: MPL-2.0 and MIT) | MIT, BSD-3-Clause, Apache-2.0, MIT, Apache-2.0 | dependencies of faster-whisper |
| torch (optional extra `sounds`) | BSD-3-Clause | music detection |
| nvidia-cublas-cu12, nvidia-cudnn-cu12 (optional extra `gpu`) | NVIDIA proprietary license (not open source; installed by you from PyPI, never bundled here) | Whisper on an NVIDIA GPU |

## Programs called as subprocesses

`ffmpeg` and `ffprobe` (found on `PATH`, not bundled). FFmpeg is LGPL 2.1+ or GPL 2+ depending on how your copy was built.
video-glance only runs it as a separate program.
