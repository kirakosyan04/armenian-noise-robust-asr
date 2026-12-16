# Noise-Robust Armenian Speech Recognition

[![CI](https://github.com/kirakosyan04/armenian-noise-robust-asr/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/kirakosyan04/armenian-noise-robust-asr/actions/workflows/ci.yml)


An ASR research project focused on improving Armenian
speech recognition under noisy acoustic conditions.

Developed by Davit Kirakosyan as a final Machine Learning
Engineer project at Armenian Code Academy (ACA).

## Key Results

Evaluated on 800 held-out audio samples.

| Metric | Baseline | Proposed Model | Relative Reduction |
|---|---:|---:|---:|
| WER | 33.18% | 28.72% | 13.46% |
| CER | 16.11% | 13.27% | 17.60% |

## Architecture

```mermaid
flowchart LR
    A[Noisy Audio] --> B[Fine-tuned FRCRN denoiser]
    B --> C[Enhanced Audio]
    C --> D[Frozen FastConformer]
    D --> E[CTC Decoder]
    E --> F[Armenian Text]
```

The proposed system integrates FRCRN speech enhancement
with NVIDIA FastConformer Hybrid.

FastConformer remains frozen, while selected FRCRN
decoder layers are fine-tuned using the ASR CTC objective.

## Dataset and Noise Augmentation

- Approximately 60 hours of clean Armenian speech
  available for training.
- 15 different noise types.
- Three noise intensity levels: weak, medium and strong.
- Noise intensity ranges were selected with the goal of
  preserving human speech intelligibility, even under
  strong noise conditions.
- Separate training and evaluation datasets.

## Research Experiments

[Detailed research experiments](experiments/README.md)


### 1. Layer-wise Representation Analysis

Clean and noisy versions of the same audio were passed
through all 17 FastConformer encoder blocks.

Cosine similarity was used to investigate how internal
representations changed throughout the encoder.

The analysis revealed that representation similarity
generally increased in deeper encoder blocks.

### 2. Cosine Similarity Optimization

Representation alignment was investigated as a training
objective.

However, improving cosine similarity alone did not
produce satisfactory improvements in transcription
accuracy.

A high cosine similarity does not necessarily imply
equal representation magnitudes or identical downstream
token probabilities.

### 3. Relative Frobenius Distance

Relative Frobenius distance was investigated to account
for differences between corresponding representation
values rather than only their directions.

Representation alignment alone remained insufficient
for reliably improving ASR performance.

### 4. Gradient Conflict Analysis

The gradients of the CTC objective and representation
distance objectives were analyzed.

Conflicting gradient directions were observed, showing
that reducing representation distance does not
necessarily improve the ASR objective.

### 5. Final Approach

Based on these experiments, the final approach focused
on ASR-oriented speech enhancement.

Selected FRCRN decoder layers, comprising **811,562 trainable parameters**, were fine-tuned using CTC loss while keeping FastConformer frozen.


## Evaluation Methodology

Both the baseline and proposed model use CTC decoding.

Evaluation was performed on 800 held-out audio samples:

| Noise Level | Samples |
|---|---:|
| Clean | 120 |
| Weak | 80 |
| Medium | 360 |
| Strong | 240 |
| Total | 800 |

Word Error Rate (WER) and Character Error Rate (CER)
were used as evaluation metrics.

Spaces were excluded from CER calculations.

WER and CER are computed at the corpus level by
aggregating edit errors across all evaluation samples
and dividing by the total number of reference words
or characters, respectively.

The reported results were independently reproduced
from all 800 evaluation records.

## Evaluation Results

### Word Error Rate

| Noise Level | FastConformer | Proposed Model |
|---|---:|---:|
| Clean | 5.46% | 6.01% |
| Weak | 14.13% | 11.36% |
| Medium | 41.29% | 34.28% |
| Strong | 41.26% | 37.50% |
| Overall | 33.18% | 28.72% |



### Character Error Rate

| Noise Level | FastConformer | Proposed Model |
|---|---:|---:|
| Clean | 1.64% | 1.84% |
| Weak | 4.84% | 3.88% |
| Medium | 20.10% | 15.89% |
| Strong | 21.35% | 18.37% |
| Overall | 16.11% | 13.27% |



Detailed aggregate results are available in
[evaluation/summary.csv](evaluation/summary.csv).

## Limitations

- Slight performance degradation on clean speech.
- Recognition errors remain under strong noise.
- Noise intensity selection was based on perceptual
  intelligibility rather than a formal listening study.
- Evaluation primarily focuses on synthetic noise.
- Further evaluation on real-world noisy recordings
  is needed.

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/kirakosyan04/armenian-noise-robust-asr.git
cd armenian-noise-robust-asr

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Inference

Provide a 16 kHz Armenian audio file:

```bash
python inference.py path/to/audio.wav
```

Model weights are downloaded automatically and cached
locally during the first execution.

## Model Weights

- [Fine-tuned FRCRN checkpoint](https://huggingface.co/Davit22419/armenian-noise-robust-asr)
- [NVIDIA FastConformer Hybrid](https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc)

Large model files are hosted externally rather than
included in the current GitHub source tree.

## References and Credits

- [FRCRN paper](https://arxiv.org/abs/2206.07293)
- [FastConformer paper](https://arxiv.org/abs/2305.05084)
- [Original FRCRN model](https://modelscope.cn/models/iic/speech_frcrn_ans_cirm_16k)
- NVIDIA NeMo
- Armenian Code Academy

The original FRCRN model was modified through
ASR-oriented fine-tuning. FastConformer weights
remain unchanged.

Original model licenses and attribution apply.

## Author

Davit Kirakosyan

Machine Learning Engineer — ACA Final Project
