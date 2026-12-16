# Training and evaluation

Run all commands from the repository root in the Python 3.11 environment.

The scripts preserve the original optimization and noise-mixing procedure,
with configurable paths and device selection. Only inference has been tested
in a fresh environment; these refactored research scripts have not yet been
run end-to-end. CUDA and CPU paths are provided but have not been validated.

## Data layout

Set `ASR_DATA_ROOT` and `ASR_NOISE_DIR` to your own dataset directories.
The speech data and noise recordings are not distributed with this repository.

```
$ASR_DATA_ROOT/
  train.jsonl
  FRCRN_Validation_500/
    val.jsonl
  Final_Test/
    test_manifest_800.jsonl
$ASR_NOISE_DIR/
  DEMAND_DKITCHEN_60s.wav
  ... (15 noise recordings; see NOISE_CONFIG in training/common.py)
```

Training and validation manifest rows contain `path` and `text`; validation
also requires `level`. Test rows contain `id`, `path`, `text`, and `level`.
Paths may be absolute or relative to their respective manifest directory.
Audio must be 16 kHz. Use only data you have permission to use.

## Configuration

```bash
export ASR_DATA_ROOT=/path/to/speech-data
export ASR_NOISE_DIR=/path/to/noise-data
# Optional: export ASR_DEVICE=mps  # cpu, cuda, or mps
```

The scripts automatically retrieve the base FRCRN and pinned FastConformer
weights. Training writes checkpoints and validation logs under ASR_DATA_ROOT.
Use a separate data/run directory if you do not want to resume an old run.

## Training

```bash
python -m training.train
```

## Evaluation

```bash
python -m evaluation.evaluate
```

The evaluation uses the published step-270 FRCRN checkpoint by default.
`ASR_FRCRN_CHECKPOINT` optionally specifies a trusted local checkpoint.
`ASR_TEST_DIR` optionally overrides the test directory. The script resumes
from its `results_800.jsonl`; use a new output directory for a fresh evaluation.

The original scripts periodically exit with status 75 for memory management.
Repeat the same command to resume, or use a shell loop that retries only on 75:

```bash
while true; do
    python -m evaluation.evaluate
    code=$?
    [ "$code" -eq 75 ] || break
done
```

For training, substitute `python -m training.train` in the loop.
The macOS swap safeguard is disabled on other platforms.

## Aggregate metrics

```bash
python -m evaluation.summarize /path/to/results_800.jsonl
```

The summarizer calculates corpus-level WER/CER from normalized reference and
hypothesis texts, with spaces excluded from CER. It can compare its results
against the published CSV using `--expected evaluation/summary.csv`.
