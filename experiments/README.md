# Research Experiments

## Objective

Improve Armenian speech recognition under noisy
conditions while preserving recognition accuracy.

## Experiment 1: Layer-wise Representation Analysis

Analyzed clean and noisy speech representations
across the 17 FastConformer encoder blocks.

Cosine similarity generally increased in deeper
encoder blocks.

## Experiment 2: Cosine Similarity Loss

Investigated representation alignment using cosine
similarity as an optimization objective.

Higher representation similarity did not guarantee
better transcription accuracy.

## Experiment 3: Relative Frobenius Distance

Investigated representation alignment using relative
Frobenius distance to account for differences in
matrix values and magnitudes.

This objective did not provide satisfactory ASR
improvements.

## Experiment 4: Gradient Conflict

Analyzed gradient alignment between the CTC loss
and representation distance objectives.

Conflicting gradient directions were observed,
indicating that the objectives could compete
during optimization.

## Final Approach

Fine-tuned selected layers of the second FRCRN U-Net:

- decoder5
- decoder6
- fsmn_dec5
- fsmn_dec6
- se_layer_dec5
- linear

FastConformer was kept frozen throughout training.

Training configuration:

- Optimizer: AdamW
- Learning rate: 1e-5
- Gradient accumulation: 8
- Training objective: CTC loss
- Final checkpoint: Step 270

The final approach improved both overall WER and CER
on the held-out evaluation dataset.
