# Noise-Robust Armenian ASR

**Author:** Davit Kirakosyan

**ACA Final Project**

## Overview

An Armenian automatic speech recognition system
designed to improve recognition accuracy under
noisy acoustic conditions.

## Architecture

Noisy Audio
    -> Fine-tuned FRCRN (Step 270)
    -> Mel Spectrogram
    -> NVIDIA FastConformer Encoder
    -> CTC Decoder
    -> Armenian Text

## Training Methodology

- FRCRN was fine-tuned using CTC loss.
- FastConformer parameters remained frozen.
- Selected FRCRN decoder layers were trainable.
- Learning rate: 1e-5.
- Gradient accumulation: 8.
- Final checkpoint: optimizer step 270.
- 15 different environmental noise types.

## Evaluation Results

Evaluation was performed on 800 audio samples.

Baseline: NVIDIA FastConformer without enhancement.

Proposed model: FRCRN Step 270 + FastConformer.

| Noise level | Samples | Baseline WER | Our WER | Baseline CER | Our CER |
|---|---:|---:|---:|---:|---:|
| Clean | 120 | 5.46% | 6.01% | 1.64% | 1.84% |
| Weak | 80 | 14.13% | 11.36% | 4.84% | 3.88% |
| Medium | 360 | 41.29% | 34.28% | 20.10% | 15.89% |
| Strong | 240 | 41.26% | 37.50% | 21.35% | 18.37% |
| Overall | 800 | 33.18% | 28.72% | 16.11% | 13.27% |

### Overall Improvement

- Absolute WER reduction: 4.47 percentage points.
- Relative WER reduction: 13.46%.
- Absolute CER reduction: 2.84 percentage points.
- Relative CER reduction: 17.60%.

The proposed model improves recognition across
all noisy categories, with a small degradation
on clean speech.

## Installation

Prerequisites:

- Python 3.11
- Git
- Git LFS
- Internet connection for dependency installation
  and initial FRCRN model initialization

Clone the repository:

    git lfs install
    git clone https://github.com/kirakosyan04/armenian-noise-robust-asr.git
    cd armenian-noise-robust-asr
    git lfs pull

Create a virtual environment:

    python3.11 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

## Inference

Provide a WAV audio file sampled at 16 kHz.

    python inference.py /path/to/audio.wav

The model automatically selects CUDA, Apple MPS,
or CPU, depending on availability.

The output is recognized Armenian text.

## Repository Structure

    armenian-noise-robust-asr/
    ├── final_model/
    │   ├── frcrn_step270.pt
    │   └── fastconformer.nemo
    ├── inference.py
    ├── requirements.txt
    ├── .gitattributes
    └── README.md

## Model Credits

NVIDIA FastConformer:
https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc

FRCRN base model:
https://modelscope.cn/models/iic/speech_frcrn_ans_cirm_16k

FRCRN fine-tuning and system integration:
Davit Kirakosyan.

## Model Licenses

- NVIDIA FastConformer: CC BY 4.0.
  https://creativecommons.org/licenses/by/4.0/legalcode
  Original NVIDIA weights are unchanged.
- FRCRN: Apache License 2.0.
  Original model by Alibaba/iic.
  Modified by Davit Kirakosyan through CTC-based fine-tuning (Step 270).
