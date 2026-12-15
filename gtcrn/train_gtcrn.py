import torch
import sys
from pathlib import Path
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

device = torch.device("mps")

GTCRN_DIR = Path.home() / "GTCRN_Training/gtcrn"
sys.path.insert(0, str(GTCRN_DIR))

from gtcrn import GTCRN

gtcrn_model = GTCRN()

checkpoint = torch.load(
    GTCRN_DIR / "checkpoints/model_trained_on_dns3.tar",
    map_location="cpu",
    weights_only=False
)

gtcrn_model.load_state_dict(checkpoint["model"])
gtcrn_model = gtcrn_model.to(device).train()

print("GTCRN loaded OK")

model = EncDecHybridRNNTCTCBPEModel.from_pretrained(
    model_name="nvidia/stt_hy_fastconformer_hybrid_large_pc",
    map_location="cpu"
)

model.change_decoding_strategy(decoder_type="ctc")
model.encoder.set_default_att_context_size([-1, -1])

model = model.to(device).eval()
model.requires_grad_(False)
model.preprocessor.cpu()

print("FastConformer loaded OK")
print("Device:", device)

import os
import gc
import json
import time
import math
import random
import numpy as np
import pandas as pd
import torch
import soundfile as sf

from pathlib import Path
from tqdm.auto import tqdm
from jiwer import process_words, process_characters

SEED = 42
SR = 16000

EPOCHS = 2
BATCH_SIZE = 8

LEARNING_RATE = 1e-4
MIN_LR = 1e-5
GRAD_CLIP = 1.0

CLEAN_PROB = 0.15
WEAK_PROB = 0.10
MEDIUM_PROB = 0.45
STRONG_PROB = 0.30

VALIDATE_EVERY_STEPS = 500
CHECKPOINT_EVERY_SECONDS = 15 * 60
MAX_TRAINING_SECONDS = float("inf")

DATA_DIR = Path.home() / "armenian_dataset/real_data"
NOISE_DIR = Path.home() / "GTCRN_Training/noises"
RUN_DIR = Path.home() / "GTCRN_Training/training_run"

for folder in ["checkpoints", "logs", "plots"]:
    (RUN_DIR / folder).mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", device)
print("Run directory:", RUN_DIR)

featurizer = model.preprocessor.featurizer.cpu().eval()

featurizer.use_grads = True

# Հեռացնում ենք no_grad wrapper-ը
if hasattr(featurizer.forward, "__wrapped__"):
    import types
    raw = featurizer.forward.__wrapped__
    featurizer.forward = raw if getattr(raw, "__self__", None) is not None else types.MethodType(raw, featurizer)



# min, preferred, max
ALPHA_RANGES = {
    "DKITCHEN": (3.00, 3.00, 6.00),
    "DLIVING":  (1.25, 2.00, 2.25),
    "NFIELD":   (3.00, 6.00, 6.00),
    "NPARK":    (0.75, 1.50, 1.75),
    "NRIVER":   (0.75, 1.50, 2.00),
    "OHALLWAY": (2.70, 6.00, 6.00),
    "OMEETING": (0.50, 1.00, 1.00),
    "OOFFICE":  (5.50, 6.00, 6.00),
    "PCAFETER": (0.70, 1.25, 1.35),
    "PRESTO":   (0.50, 0.75, 1.00),
    "PSTATION": (1.00, 2.00, 2.00),
    "SPSQUARE": (2.00, 3.80, 4.15),
    "STRAFFIC": (1.05, 2.00, 2.50),
    "TMETRO":   (1.75, 3.00, 3.75),
    "TBUS":     (5.75, 6.00, 6.00),
}

NOISES = {}

for name in ALPHA_RANGES:

    path = NOISE_DIR / f"DEMAND_{name}_60s.wav"

    x, sr = sf.read(path, dtype="float32")

    assert sr == SR
    assert x.ndim == 1
    assert np.isfinite(x).all()

    NOISES[name] = x

    print(f"{name:12s} | {len(x)/SR:.2f} sec")

assert len(NOISES) == 15

print("\nTotal noise types:", len(NOISES))

def load_manifest(filename):

    samples = []

    with open(DATA_DIR / filename, encoding="utf-8") as f:

        for line in tqdm(f, desc=filename):

            s = json.loads(line)

            path = DATA_DIR / Path(s["path"]).name

            assert path.exists(), path

            tokens = model.tokenizer.text_to_ids(s["text"])

            if not tokens:
                continue

            samples.append({
                "path": str(path),
                "text": s["text"],
                "seconds": s["seconds"],
                "tokens": tokens
            })

    return samples


TRAIN = load_manifest("train.jsonl")
VAL = load_manifest("val.jsonl")

print("\nTrain samples:", len(TRAIN))
print("Validation samples:", len(VAL))

print("Train hours:",
      sum(s["seconds"] for s in TRAIN) / 3600)

print("Validation hours:",
      sum(s["seconds"] for s in VAL) / 3600)

print("Steps per epoch:",
      math.ceil(len(TRAIN) / BATCH_SIZE))

LEVELS = ["clean", "weak", "medium", "strong"]

PROBS = [
    CLEAN_PROB,
    WEAK_PROB,
    MEDIUM_PROB,
    STRONG_PROB
]

def rms(x):
    return np.sqrt(
        np.mean(x.astype(np.float64) ** 2)
    )


def augment_audio(x, rng, level=None):

    if level is None:
        level = rng.choice(LEVELS, p=PROBS)

    if level == "clean":
        return x.copy(), level, "none", 0.0

    name = str(rng.choice(list(NOISES)))

    low, preferred, high = ALPHA_RANGES[name]

    if level == "weak":
        alpha = rng.uniform(0.1 * low, low)

    elif level == "medium":
        a = max(low, 0.8 * preferred)
        b = min(high, 1.2 * preferred)
        alpha = rng.uniform(a, b)

    else:
        alpha = rng.uniform(
            max(low, 0.85 * high), high
        )

    noise = NOISES[name]

    if len(noise) < len(x):
        noise = np.tile(
            noise,
            math.ceil(len(x) / len(noise)) + 1
        )

    start = rng.integers(
        0, len(noise) - len(x) + 1
    )

    n = noise[start:start + len(x)].copy()

    noise_rms = rms(n)

    if noise_rms < 1e-8:
        raise ValueError(f"Silent noise: {name}")

    n *= alpha * rms(x) / noise_rms

    y = x + n

    # Clipping-ից պաշտպանություն
    gain = min(
        1.0,
        0.99 / max(
            np.abs(x).max(),
            np.abs(n).max(),
            np.abs(y).max(),
            1e-8
        )
    )

    return (
        (y * gain).astype(np.float32),
        level,
        name,
        float(alpha)
    )

def make_batches(samples, epoch):

    rng = np.random.default_rng(SEED + epoch)

    indices = rng.permutation(len(samples)).tolist()

    batches = []

    bucket_size = BATCH_SIZE * 100

    for start in range(0, len(indices), bucket_size):

        bucket = indices[start:start + bucket_size]

        bucket.sort(
            key=lambda i: samples[i]["seconds"]
        )

        for j in range(0, len(bucket), BATCH_SIZE):
            batches.append(bucket[j:j + BATCH_SIZE])

    rng.shuffle(batches)

    return batches


def prepare_batch(samples, indices, rng):

    audios = []
    tokens = []
    metadata = []

    for idx in indices:

        s = samples[idx]

        x, sr = sf.read(s["path"], dtype="float32")

        assert sr == SR
        assert x.ndim == 1

        y, level, noise, alpha = augment_audio(x, rng)

        audios.append(torch.from_numpy(y))
        tokens.append(s["tokens"])

        metadata.append({
            "level": level,
            "noise": noise,
            "alpha": alpha,
            "seconds": len(x) / SR
        })

    lengths = torch.tensor(
        [len(x) for x in audios],
        dtype=torch.long
    )

    audio = torch.nn.utils.rnn.pad_sequence(
        audios,
        batch_first=True
    )

    target_lengths = torch.tensor(
        [len(t) for t in tokens],
        dtype=torch.long
    )

    targets = torch.tensor(
        [t for seq in tokens for t in seq],
        dtype=torch.long
    )

    required_frames = torch.tensor([
        len(seq) + sum(
            a == b for a, b in zip(seq, seq[1:])
        )
        for seq in tokens
    ])

    return {
        "audio": audio,
        "lengths": lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "required_frames": required_frames,
        "metadata": metadata
    }



import torch.nn.functional as F

window = torch.hann_window(512).sqrt()


def forward_pipeline(batch):

    audio = batch["audio"]
    lengths = batch["lengths"]

    spec = torch.stft(
        audio,
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=window,
        return_complex=True
    )

    enhanced_spec = gtcrn_model(
        torch.view_as_real(spec)
        .contiguous()
        .to(device)
    )

    enhanced_audio = torch.istft(
        torch.view_as_complex(
            enhanced_spec.cpu().contiguous()
        ),
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=window,
        length=audio.shape[-1]
    )

    # Զրոյացնում ենք padding հատվածները
    mask = (
        torch.arange(audio.shape[-1])[None, :]
        < lengths[:, None]
    )

    enhanced_audio = enhanced_audio * mask

    features, feature_lengths = featurizer(
        enhanced_audio,
        lengths
    )

    encoded, encoded_lengths = model.encoder(
        audio_signal=features.to(device),
        length=feature_lengths.to(device)
    )

    log_probs = model.ctc_decoder(
        encoder_output=encoded
    )

    encoded_lengths = encoded_lengths.cpu().long()

    if torch.any(
        encoded_lengths < batch["required_frames"]
    ):
        raise ValueError("Insufficient CTC frames")

    loss = F.ctc_loss(
        log_probs.cpu().transpose(0, 1),
        batch["targets"],
        encoded_lengths,
        batch["target_lengths"],
        blank=log_probs.shape[-1] - 1,
        reduction="mean",
        zero_infinity=False
    )

    return loss, log_probs, encoded_lengths

checkpoint = torch.load(
    GTCRN_DIR / "checkpoints/model_trained_on_dns3.tar",
    map_location="cpu",
    weights_only=False
)

gtcrn_model.load_state_dict(checkpoint["model"])

gtcrn_model.to(device)
gtcrn_model.train()
gtcrn_model.zero_grad(set_to_none=True)

model.eval()
model.requires_grad_(False)

featurizer.eval()
featurizer.use_grads = True

PRETRAINED_STATE = {
    k: v.detach().cpu().clone()
    for k, v in gtcrn_model.state_dict().items()
}

optimizer = torch.optim.AdamW(
    [p for p in gtcrn_model.parameters()
     if p.requires_grad],
    lr=LEARNING_RATE
)

print("GTCRN trainable parameters:",
      sum(p.numel() for p in gtcrn_model.parameters()
          if p.requires_grad))

print("FastConformer trainable parameters:",
      sum(p.numel() for p in model.parameters()
          if p.requires_grad))

gc.collect()
torch.mps.empty_cache()

TARGET_TRAIN_HOURS = 60
EPOCHS = 2
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 1
LOSS_SCALE = 128.0
MAX_TRAINING_SECONDS = float("inf")
subset_path = RUN_DIR / "logs/train_subset.jsonl"
with open(subset_path, encoding="utf-8") as f:
    TRAIN_SUBSET = [json.loads(line) for line in f if line.strip()]
for sample in TRAIN_SUBSET:
    assert Path(sample['path']).is_file(), sample['path']
TRAIN_HOURS = sum(x['seconds'] for x in TRAIN_SUBSET) / 3600
print('Saved subset:', len(TRAIN_SUBSET), TRAIN_HOURS)


MAX_BATCH_SIZE = 8
MAX_PADDED_SECONDS = 64.0

def make_batches(samples, epoch):

    rng = np.random.default_rng(SEED + epoch)
    indices = rng.permutation(len(samples)).tolist()

    batches = []
    bucket_size = MAX_BATCH_SIZE * 100

    for start in range(0, len(indices), bucket_size):

        bucket = indices[start:start + bucket_size]
        bucket.sort(key=lambda i: samples[i]["seconds"])

        current = []

        for idx in bucket:

            candidate = current + [idx]

            padded_seconds = (
                len(candidate) *
                max(samples[i]["seconds"] for i in candidate)
            )

            if current and (
                len(candidate) > MAX_BATCH_SIZE
                or padded_seconds > MAX_PADDED_SECONDS
            ):
                batches.append(current)
                current = [idx]
            else:
                current = candidate

        if current:
            batches.append(current)

    rng.shuffle(batches)
    return batches



import re
import unicodedata

VAL_BATCH_SIZE = 8
VAL_SEED = SEED + 5000
QUICK_VAL_SIZE = 500

val_rng = np.random.default_rng(VAL_SEED)

QUICK_VAL_INDICES = sorted(
    val_rng.choice(
        len(VAL),
        size=QUICK_VAL_SIZE,
        replace=False
    ).tolist()
)

FULL_VAL_INDICES = list(range(len(VAL)))


def normalize_text(text):

    text = unicodedata.normalize("NFC", text.lower())

    text = "".join(
        c for c in text
        if not unicodedata.category(c).startswith("P")
    )

    return " ".join(text.split())


def greedy_decode(log_probs, encoded_lengths):

    predictions = log_probs.detach().cpu().argmax(dim=-1)

    blank_id = log_probs.shape[-1] - 1

    texts = []

    for prediction, length in zip(
        predictions, encoded_lengths
    ):

        ids = prediction[:int(length)]

        ids = torch.unique_consecutive(ids)

        ids = ids[ids != blank_id].tolist()

        text = model.tokenizer.ids_to_text(ids)

        texts.append(text)

    return texts


def prepare_validation_batch(indices):

    batches = []

    for idx in indices:

        rng = np.random.default_rng(VAL_SEED + idx)

        sample_batch = prepare_batch(
            VAL, [idx], rng
        )

        batches.append(sample_batch)

    audios = [
        b["audio"][0] for b in batches
    ]

    return {
        "audio": torch.nn.utils.rnn.pad_sequence(
            audios, batch_first=True
        ),
        "lengths": torch.cat([
            b["lengths"] for b in batches
        ]),
        "targets": torch.cat([
            b["targets"] for b in batches
        ]),
        "target_lengths": torch.cat([
            b["target_lengths"] for b in batches
        ]),
        "required_frames": torch.cat([
            b["required_frames"] for b in batches
        ]),
        "metadata": [
            b["metadata"][0] for b in batches
        ]
    }


@torch.no_grad()
def run_validation(full=False):

    was_training = gtcrn_model.training

    gtcrn_model.eval()
    model.eval()

    indices = (
        FULL_VAL_INDICES if full
        else QUICK_VAL_INDICES
    )

    indices = sorted(
        indices,
        key=lambda i: VAL[i]["seconds"]
    )

    references = []
    hypotheses = []

    total_loss = 0.0
    total_samples = 0

    rows = []

    start_time = time.perf_counter()

    try:

        for start in tqdm(
            range(0, len(indices), VAL_BATCH_SIZE),
            desc="Full validation" if full else "Quick validation",
            leave=False
        ):

            batch_indices = indices[
                start:start + VAL_BATCH_SIZE
            ]

            batch = prepare_validation_batch(
                batch_indices
            )

            with torch.autocast(
                device_type="mps",
                enabled=False
            ):

                loss, log_probs, encoded_lengths = (
                    forward_pipeline(batch)
                )

            if not torch.isfinite(loss).item():
              print("Problematic indices:", batch_indices)
              print("Loss:", loss.item())
              print("Audio lengths:", batch["lengths"])
              print("Encoded lengths:", encoded_lengths)
              print("Required frames:", batch["required_frames"])

              print(
                   "Finite log_probs:",
                   torch.isfinite(log_probs).all().item()
             )


            predictions = greedy_decode(
                log_probs,
                encoded_lengths
            )

            total_loss += loss.item() * len(batch_indices)
            total_samples += len(batch_indices)

            for idx, prediction, meta in zip(
                batch_indices,
                predictions,
                batch["metadata"]
            ):

                reference = normalize_text(
                    VAL[idx]["text"]
                )

                hypothesis = normalize_text(
                    prediction
                )

                references.append(reference)
                hypotheses.append(hypothesis)

                rows.append({
                    "index": idx,
                    "reference": reference,
                    "prediction": hypothesis,
                    "noise_level": meta["level"],
                    "noise_type": meta["noise"],
                    "alpha": meta["alpha"]
                })

            del batch, loss, log_probs, encoded_lengths

        word_result = process_words(
            references,
            hypotheses
        )

        char_result = process_characters(
            [r.replace(" ", "") for r in references],
            [h.replace(" ", "") for h in hypotheses]
        )

        metrics = {
            "validation_type": "full" if full else "quick",
            "samples": total_samples,
            "loss": total_loss / total_samples,
            "wer": word_result.wer * 100,
            "cer": char_result.cer * 100,
            "seconds": time.perf_counter() - start_time
        }

        return metrics, pd.DataFrame(rows)

    finally:

        gtcrn_model.train(was_training)

        gc.collect()
        torch.mps.empty_cache()


print("Validation functions ready")
print("Quick validation samples:", len(QUICK_VAL_INDICES))
print("Full validation samples:", len(FULL_VAL_INDICES))
print("Validation batch size:", VAL_BATCH_SIZE)

baseline_metrics = pd.read_csv(
    RUN_DIR / "logs/baseline_metrics.csv"
).iloc[0].to_dict()

baseline_predictions = pd.read_csv(
    RUN_DIR / "logs/baseline_predictions.csv"
)

print(baseline_metrics)

TOTAL_STEPS = sum(len(make_batches(TRAIN_SUBSET, e)) for e in range(EPOCHS))
from collections import deque
from datetime import datetime

CHECKPOINT_DIR = RUN_DIR / "checkpoints"
LOG_DIR = RUN_DIR / "logs"
PLOT_DIR = RUN_DIR / "plots"

for folder in [CHECKPOINT_DIR, LOG_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

VALIDATE_EVERY_STEPS = 500
CHECKPOINT_EVERY_SECONDS = 5 * 60
CHECKPOINT_EVERY_STEPS = 25
MAX_SWAP_MB = 2048
LOG_EVERY_STEPS = 1

config = {
    "train_hours": TRAIN_HOURS,
    "train_samples": len(TRAIN_SUBSET),
    "validation_samples": len(VAL),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "total_steps": TOTAL_STEPS,
    "learning_rate": LEARNING_RATE,
    "min_lr": MIN_LR,
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR",
    "gradient_clip": GRAD_CLIP,
    "initial_loss_scale": LOSS_SCALE,
    "training_precision": "FP16 mixed",
    "validation_precision": "FP32",
    "noise_probabilities": dict(zip(LEVELS, PROBS)),
    "alpha_ranges": ALPHA_RANGES,
    "seed": SEED
}




def format_time(seconds):

    seconds = max(0, int(seconds))

    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)

    return f"{h:02d}:{m:02d}:{s:02d}"


def atomic_save(state, path):

    path = Path(path)
    temp_path = path.with_suffix(".tmp")

    torch.save(state, temp_path)

    os.replace(temp_path, path)


def save_checkpoint(
    filename,
    epoch,
    next_batch,
    global_step,
    optimizer,
    scheduler,
    rng,
    loss_scale,
    best_wer,
    processed_seconds,
    elapsed_seconds,
    training_rows,
    validation_rows,
    noise_counts,
    skipped_steps
):

    state = {
        "model": gtcrn_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),

        "epoch": epoch,
        "next_batch": next_batch,
        "global_step": global_step,

        "loss_scale": loss_scale,
        "best_wer": best_wer,

        "processed_seconds": processed_seconds,
        "elapsed_seconds": elapsed_seconds,

        "numpy_rng": rng.bit_generator.state,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "mps_rng": torch.mps.get_rng_state(),

        "training_rows": training_rows,
        "validation_rows": validation_rows,
        "noise_counts": noise_counts,
        "skipped_steps": skipped_steps,

        "config": config
    }

    atomic_save(
        state,
        CHECKPOINT_DIR / filename
    )


def save_logs(training_rows, validation_rows, noise_counts):

    pd.DataFrame(training_rows).to_csv(
        LOG_DIR / "training_log.csv",
        index=False
    )

    pd.DataFrame(validation_rows).to_csv(
        LOG_DIR / "validation_log.csv",
        index=False
    )

    noise_rows = [
        {
            "noise_level": level,
            "noise_type": noise,
            "count": count
        }
        for (level, noise), count in noise_counts.items()
    ]

    pd.DataFrame(noise_rows).to_csv(
        LOG_DIR / "noise_statistics.csv",
        index=False
    )


print("Checkpoint system ready")
print("Logging system ready")
print("Configuration saved")
print("Checkpoint directory:", CHECKPOINT_DIR)

EPOCH_BATCH_COUNTS = [
    len(make_batches(TRAIN_SUBSET, epoch=e))
    for e in range(EPOCHS)
]

TOTAL_STEPS = sum(EPOCH_BATCH_COUNTS)

config.update({
    "batch_size": MAX_BATCH_SIZE,
    "batching": "dynamic",
    "max_padded_seconds": MAX_PADDED_SECONDS,
    "epoch_batch_counts": EPOCH_BATCH_COUNTS,
    "total_steps": TOTAL_STEPS,
    "activation_checkpointing": False,
    "training_precision": "FP16 with FP32 fallback"
})



print("Batches per epoch:", EPOCH_BATCH_COUNTS)
print("Total steps:", TOTAL_STEPS)
print("Configuration updated")
import shutil
p = CHECKPOINT_DIR / 'latest.pt'
ck = torch.load(p, map_location='cpu', weights_only=False)
# Floating point sum order can differ only if the subset was changed.
old_config = dict(ck['config'])
old_config['activation_checkpointing'] = False
assert old_config == config, 'Checkpoint config mismatch; no files changed'
assert ck['global_step'] >= 253, 'Unexpected checkpoint'
assert ck['global_step'] == sum(EPOCH_BATCH_COUNTS[:ck['epoch']]) + ck['next_batch'], 'Checkpoint cursor mismatch'
backup = CHECKPOINT_DIR / 'resume_original_253.pt'
if not backup.exists(): shutil.copy2(p, backup)
print('Verified checkpoint:', ck['global_step'], ck['next_batch'])
del ck


from collections import Counter
from tqdm.std import tqdm

RESUME = True

import subprocess
import re

MAX_TRAINING_SECONDS = float("inf")
MAX_SWAP_MB = 2048
LOG_EVERY_STEPS = 1

latest_path = CHECKPOINT_DIR / "latest.pt"

if RESUME and not latest_path.is_file():
    raise FileNotFoundError(f"Missing checkpoint: {latest_path}")

model.eval()
model.requires_grad_(False)

gtcrn_model.load_state_dict(PRETRAINED_STATE)
gtcrn_model.train()
gtcrn_model.zero_grad(set_to_none=True)

gc.collect()
torch.mps.empty_cache()

optimizer = torch.optim.AdamW(
    [
        p for p in gtcrn_model.parameters()
        if p.requires_grad
    ],
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=TOTAL_STEPS,
    eta_min=MIN_LR
)

trainable_params = [
    p for p in gtcrn_model.parameters()
    if p.requires_grad
]

rng = np.random.default_rng(SEED + 1000)

start_epoch = 0
start_batch = 0
global_step = 0

loss_scale = LOSS_SCALE

processed_seconds = 0.0
previous_elapsed = 0.0

skipped_steps = 0

best_wer = baseline_metrics["wer"]

training_rows = []
validation_rows = [dict(baseline_metrics)]

noise_counts = Counter()

# ==========================================
# RESUME FROM CHECKPOINT
# ==========================================

if RESUME and latest_path.exists():
    checkpoint = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=False
    )

    old_config = dict(checkpoint["config"])
    old_config["activation_checkpointing"] = False
    if old_config != config:
        raise RuntimeError(
            "Checkpoint configuration does not match"
        )

    gtcrn_model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    start_epoch = checkpoint["epoch"]
    start_batch = checkpoint["next_batch"]

    global_step = checkpoint["global_step"]

    loss_scale = checkpoint["loss_scale"]
    best_wer = checkpoint["best_wer"]

    processed_seconds = checkpoint["processed_seconds"]
    previous_elapsed = checkpoint["elapsed_seconds"]

    training_rows = checkpoint["training_rows"]
    validation_rows = checkpoint["validation_rows"]

    noise_counts = Counter(
        checkpoint["noise_counts"]
    )

    skipped_steps = checkpoint["skipped_steps"]

    rng.bit_generator.state = checkpoint["numpy_rng"]

    random.setstate(checkpoint["python_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    torch.mps.set_rng_state(checkpoint["mps_rng"])

    del checkpoint

    print("Resuming from checkpoint")
    print("Epoch:", start_epoch + 1)
    print("Global step:", global_step)

else:

    print("Starting new training")

    atomic_save(
        {
            "model": PRETRAINED_STATE,
            "wer": best_wer,
            "epoch": 0,
            "step": 0
        },
        CHECKPOINT_DIR / "best.pt"
    )



# FIXED_LOW_LR
NEW_LR = 1e-5

for group in optimizer.param_groups:
    group["lr"] = NEW_LR
    group["initial_lr"] = NEW_LR

scheduler.base_lrs = [
    NEW_LR for _ in optimizer.param_groups
]

scheduler.eta_min = NEW_LR

scheduler._last_lr = [
    NEW_LR for _ in optimizer.param_groups
]

print(
    f"FIXED LEARNING RATE: {NEW_LR}",
    flush=True
)


rolling_loss = deque(
    [
        r["loss"] for r in training_rows[-100:]
        if np.isfinite(r["loss"])
    ],
    maxlen=100
)

training_start = time.perf_counter()
last_checkpoint_time = training_start
resume_step = global_step
resume_audio = processed_seconds

def swap_used_mb():
    output = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([\d.]+)\s*([KMG])", output)
    if not match:
        raise RuntimeError("Cannot read swap usage")
    return float(match[1]) * {"K": 1/1024, "M": 1, "G": 1024}[match[2]]

total_audio_seconds = TRAIN_HOURS * 3600 * EPOCHS

total_validation_seconds = (
    baseline_metrics["seconds"] * EPOCHS
    + baseline_metrics["seconds"]
      * QUICK_VAL_SIZE / len(VAL)
      * (TOTAL_STEPS // VALIDATE_EVERY_STEPS)
)


def elapsed_time():

    return (
        previous_elapsed
        + time.perf_counter()
        - training_start
    )


def checkpoint_now(filename, epoch, next_batch):

    save_checkpoint(
        filename=filename,
        epoch=epoch,
        next_batch=next_batch,
        global_step=global_step,
        optimizer=optimizer,
        scheduler=scheduler,
        rng=rng,
        loss_scale=loss_scale,
        best_wer=best_wer,
        processed_seconds=processed_seconds,
        elapsed_seconds=elapsed_time(),
        training_rows=training_rows,
        validation_rows=validation_rows,
        noise_counts=dict(noise_counts),
        skipped_steps=skipped_steps
    )

    save_logs(
        training_rows,
        validation_rows,
        noise_counts
    )


# ==========================================
# TRAINING
# ==========================================

print("\n========== TRAINING START ==========")
print("Training hours:", TRAIN_HOURS)
print("Epochs:", EPOCHS)
print("Total steps:", TOTAL_STEPS)
print("Baseline WER:", baseline_metrics["wer"])
print("Loss scale:", loss_scale)
print("====================================\n")


def save_best_quick(metrics, epoch, step):
    if metrics["validation_type"] != "quick":
        return

    current_wer = float(metrics["wer"])

    if not math.isfinite(current_wer):
        return

    best_path = CHECKPOINT_DIR / "best_quick_500.pt"
    current_cer = float(metrics["cer"])
    previous_best = float("inf")
    previous_cer = float("inf")

    if best_path.exists():
        previous = torch.load(
            best_path,
            map_location="cpu",
            weights_only=False
        )
        previous_best = float(previous["wer"])
        previous_cer = float(previous.get("cer", float("inf")))
        del previous

    if (current_wer, current_cer) < (previous_best, previous_cer):
        atomic_save(
            {
                "model": {
                    k: v.detach().cpu().clone()
                    for k, v in gtcrn_model.state_dict().items()
                },
                "wer": current_wer,
                "cer": float(metrics["cer"]),
                "epoch": epoch,
                "step": step,
                "samples": metrics["samples"],
                "validation_type": "quick"
            },
            best_path
        )

        print(
            f"NEW BEST MODEL SAVED | "
            f"Step {step} | "
            f"WER {current_wer:.4f}% | "
            f"CER {metrics['cer']:.4f}%",
            flush=True
        )


def train():
    global global_step, processed_seconds, loss_scale, skipped_steps, best_wer, last_checkpoint_time
    if elapsed_time() >= MAX_TRAINING_SECONDS or swap_used_mb() >= MAX_SWAP_MB:
        print("Already at time or swap limit; existing checkpoint unchanged.", flush=True)
        return
    for epoch in range(start_epoch, EPOCHS):

        gtcrn_model.train()

        batches = make_batches(
            TRAIN_SUBSET,
            epoch=epoch
        )

        first_batch = (
            start_batch if epoch == start_epoch else 0
        )
        progress = tqdm(
            range(first_batch, len(batches)),
            total=len(batches),
            initial=first_batch,
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
            disable=True
        )

        for batch_idx in progress:


            if elapsed_time() >= MAX_TRAINING_SECONDS or swap_used_mb() >= MAX_SWAP_MB:
                checkpoint_now('latest.pt', epoch, batch_idx)
                print("Safety limit reached. Checkpoint saved.", flush=True)
                return
            step_start = time.perf_counter()

            indices = batches[batch_idx]

            batch = prepare_batch(
                TRAIN_SUBSET,
                indices,
                rng
            )

            optimizer.zero_grad(set_to_none=True)

            # Preserve buffers in case FP16 fails
            saved_buffers = {
                name: buf.detach().clone()
                for name, buf in gtcrn_model.named_buffers()
            }

            used_lr = optimizer.param_groups[0]["lr"]
            used_scale = loss_scale
            precision = "FP16"

            with torch.autocast(device_type="mps", dtype=torch.float16, cache_enabled=False):
                loss, log_probs, encoded_lengths = forward_pipeline(batch)

            finite_loss = torch.isfinite(loss).item()
            valid_step = False
            grad_norm_value = float("nan")

            if finite_loss:
                (loss * loss_scale).backward()
                if not any(p.grad is not None for p in trainable_params):
                    raise RuntimeError("GTCRN gradient disconnected")

                for p in trainable_params:
                    if p.grad is not None:
                        p.grad.div_(loss_scale)

                grad_norm_value = torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    GRAD_CLIP,
                    error_if_nonfinite=False
                ).item()

                valid_step = math.isfinite(grad_norm_value)

            # FP32 fallback
            if not valid_step:

                print(
                    f"FP16 failed at step {global_step + 1}. "
                    "Retrying in FP32..."
                )

                optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    for name, buf in gtcrn_model.named_buffers():
                        buf.copy_(saved_buffers[name])

                del loss, log_probs, encoded_lengths

                loss_scale = max(loss_scale / 2, 1.0)

                gc.collect()
                torch.mps.empty_cache()

                precision = "FP32"

                with torch.autocast(device_type="mps", enabled=False):
                    loss, log_probs, encoded_lengths = forward_pipeline(batch)

                valid_step = False
                grad_norm_value = float("nan")

                if torch.isfinite(loss).item():

                    loss.backward()
                    if not any(p.grad is not None for p in trainable_params):
                        raise RuntimeError("GTCRN gradient disconnected")

                    grad_norm_value = torch.nn.utils.clip_grad_norm_(
                        trainable_params,
                        GRAD_CLIP,
                        error_if_nonfinite=False
                    ).item()

                    valid_step = math.isfinite(grad_norm_value)

                if valid_step:
                    print("FP32 fallback successful")

            if valid_step:

                optimizer.step()
                scheduler.step()

                rolling_loss.append(loss.item())

            else:

                skipped_steps += 1

                optimizer.zero_grad(set_to_none=True)

                # Restore BatchNorm and other buffers
                with torch.no_grad():

                    for name, buf in gtcrn_model.named_buffers():

                        buf.copy_(saved_buffers[name])

                loss_scale = max(
                    loss_scale / 2,
                    1.0
                )

                print(
                    f"WARNING: Non-finite loss/gradient. "
                    f"Step skipped. New scale={loss_scale}"
                )

            torch.mps.synchronize()

            global_step += 1
            audio_seconds = (
                batch["lengths"].sum().item() / SR
            )
            processed_seconds += audio_seconds
            for meta in batch['metadata']:
                noise_counts[(meta['level'], meta['noise'])] += 1
            training_rows.append(dict(epoch=epoch+1, step=global_step, batch=batch_idx+1,
                loss=loss.item(), grad_norm=grad_norm_value, lr=used_lr,
                loss_scale=used_scale, precision=precision, valid=valid_step,
                audio_seconds=audio_seconds, processed_seconds=processed_seconds,
                elapsed_seconds=elapsed_time(), step_time=time.perf_counter()-step_start))
            del batch, loss, log_probs, encoded_lengths, saved_buffers
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.mps.empty_cache()
            swap = swap_used_mb()
            session_elapsed = time.perf_counter() - training_start
            speed = (processed_seconds - resume_audio) / max(session_elapsed, 1e-6)
            eta = max(0, total_audio_seconds - processed_seconds) / max(speed, 1e-6)
            print(f"Step {global_step}/{TOTAL_STEPS} | loss {training_rows[-1]['loss']:.5f} | {precision} | step {time.perf_counter()-step_start:.1f}s | speed {speed:.2f}x | elapsed {format_time(elapsed_time())} | ETA {format_time(eta)} | driver {torch.mps.driver_allocated_memory()/1024**3:.2f} GB | swap {swap:.0f} MB", flush=True)
            stop = swap >= MAX_SWAP_MB or elapsed_time() >= MAX_TRAINING_SECONDS or (global_step - resume_step >= 100 and global_step % VALIDATE_EVERY_STEPS != 0)
            if stop or global_step == resume_step + 1 or global_step % CHECKPOINT_EVERY_STEPS == 0 or time.perf_counter()-last_checkpoint_time >= CHECKPOINT_EVERY_SECONDS:
                checkpoint_now('latest.pt', epoch, batch_idx+1)
                last_checkpoint_time = time.perf_counter()
            if stop:
                print(f"Checkpoint saved. Stopping: swap={swap:.0f} MB, elapsed={format_time(elapsed_time())}", flush=True)
                return
            if global_step % VALIDATE_EVERY_STEPS == 0:
                checkpoint_now('latest.pt', epoch, batch_idx+1)
                metrics, predictions = run_validation(full=False)
                metrics.update(epoch=epoch+1, step=global_step)
                validation_rows.append(metrics)
                save_best_quick(metrics, epoch+1, global_step)
                predictions.to_csv(LOG_DIR / f'validation_step_{global_step}.csv', index=False)
                print(metrics, flush=True)
                checkpoint_now('latest.pt', epoch, batch_idx+1)
        checkpoint_now('latest.pt', epoch, len(batches))
        metrics, predictions = run_validation(full=(epoch == EPOCHS - 1))
        metrics.update(epoch=epoch+1, step=global_step)
        validation_rows.append(metrics)
        save_best_quick(metrics, epoch+1, global_step)
        predictions.to_csv(LOG_DIR / f'validation_epoch_{epoch+1}.csv', index=False)
        if epoch == EPOCHS - 1 and metrics['wer'] < best_wer:
            best_wer = metrics['wer']
            atomic_save(dict(model=gtcrn_model.state_dict(), wer=best_wer, epoch=epoch+1, step=global_step), CHECKPOINT_DIR / 'best.pt')
        checkpoint_now('latest.pt', epoch+1, 0)
        print(metrics, flush=True)
    print('Training complete')

train()
