# Noise-Robust Armenian ASR

ACA Final Project
Author: Davit Kirakosyan

## Overview

Improving Armenian automatic speech recognition
under noisy acoustic conditions.

## Models

- NVIDIA FastConformer Hybrid
- FRCRN speech enhancement
- GTCRN speech enhancement

## Training Data

- 60 hours of clean Armenian speech
- 15 different noise sources
- Multiple noise intensity levels

## Experiments

- Speech enhancement before recognition
- Layer-wise cosine similarity analysis
- Representation alignment
- Relative Frobenius distance loss
- CTC and distance loss gradient alignment

## Evaluation Metrics

- Word Error Rate (WER)
- Character Error Rate (CER)

## Project Structure

- frcrn/ - FRCRN training and evaluation
- gtcrn/ - GTCRN training experiments
- experiments/ - Gradient alignment analysis
- checkpoints/ - Model weights

