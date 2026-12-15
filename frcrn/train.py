import torch
import torch.nn.functional as F
import numpy as np
import inspect
import time
import json
import random
import gc
import subprocess
import re
import unicodedata
import os
import math
import sys
import soundfile as sf

from pathlib import Path
from jiwer import wer, cer
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

# ================= CONFIG =================

SEED = 42
EPOCHS = 1
ACCUM = 8
LR = 1e-5
SAVE_EVERY = 1
VAL_EVERY = 150
SWAP_LIMIT = 2048
RESTART_EVERY = 10

ROOT = Path.home() / "FRCRN_Training"
NOISE_DIR = Path.home() / "GTCRN_Training/noises"
VAL_DIR = ROOT / "FRCRN_Validation_500"
CKPT_DIR = ROOT / "checkpoints"

CKPT_DIR.mkdir(exist_ok=True)

LAST = CKPT_DIR / "last.pt"
BEST = CKPT_DIR / "best.pt"

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("mps")

# ================= MODELS =================

p = pipeline(
    Tasks.acoustic_noise_suppression,
    model='/Users/davitkirakosyan/.cache/modelscope/hub/models/iic/speech_frcrn_ans_cirm_16k',
    device="cpu"
)

frcrn = p.model.model.to(device)
frcrn.requires_grad_(False)
frcrn.eval()

for name in [
    "decoder5",
    "decoder6",
    "fsmn_dec5",
    "fsmn_dec6",
    "se_layer_dec5",
    "linear"
]:
    getattr(frcrn.unet2, name).requires_grad_(True)

params = [
    p for p in frcrn.parameters()
    if p.requires_grad
]

print("Trainable parameters:",
      sum(p.numel() for p in params), flush=True)

asr = EncDecHybridRNNTCTCBPEModel.restore_from(
    '/Users/davitkirakosyan/.cache/huggingface/hub/models--nvidia--stt_hy_fastconformer_hybrid_large_pc/snapshots/353b40909f02cf5b74a577294822d8c73fbb1ca1/stt_hy_fastconformer_hybrid_large_pc.nemo',
    map_location="cpu"
).eval()

asr.requires_grad_(False)
asr.encoder.to(device)
asr.ctc_decoder.to(device)

feat = asr.preprocessor.featurizer.cpu()
feat.use_grads = True

raw_forward = inspect.unwrap(type(feat).forward)

optimizer = torch.optim.AdamW(params, lr=LR)

# ================= DATA =================

rows = [
    json.loads(x)
    for x in open(ROOT / "train.jsonl")
]

val_rows = [
    json.loads(x)
    for x in open(VAL_DIR / "val.jsonl")
]

print("Training samples:", len(rows))
print("Validation samples:", len(val_rows))

NOISE_CONFIG = {
    "DKITCHEN":   (3, 3, 6),
    "DLIVING":    (1.25, 2, 2.25),
    "NFIELD":     (3, 6, 6),
    "NPARK":      (0.75, 1.5, 1.75),
    "NRIVER":     (0.75, 1.5, 2),
    "OHALLWAY":   (2.7, 6, 6),
    "OMEETING":   (0.5, 1, 1),
    "OOFFICE":    (5.5, 6, 6),
    "PCAFETER":   (0.7, 1.25, 1.35),
    "PRESTO":     (0.5, 0.75, 1),
    "PSTATION":   (1, 2, 2),
    "SPSQUARE":   (2, 3.8, 4.15),
    "STRAFFIC":   (1.05, 2, 2.5),
    "TMETRO":     (1.75, 3, 3.75),
    "TBUS":       (5.75, 6, 6)
}

def read_audio(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000, (path, sr)

    if x.ndim == 2:
        x = x.mean(axis=1)

    return x

noises = {}

for name in NOISE_CONFIG:
    path = NOISE_DIR / f"DEMAND_{name}_60s.wav"
    noises[name] = read_audio(path)

print("Loaded noises:", len(noises), flush=True)

def rms(x):
    return np.sqrt(np.mean(x*x) + 1e-12)

def augment(x, rng):
    level = rng.choices(
        ["clean", "weak", "medium", "strong"],
        weights=[0.15, 0.10, 0.45, 0.30]
    )[0]

    if level == "clean":
        return x, level, "-", 0.0

    name = rng.choice(list(NOISE_CONFIG))
    low, pref, high = NOISE_CONFIG[name]

    if level == "weak":
        alpha = rng.uniform(0.1*low, low)

    elif level == "medium":
        alpha = rng.uniform(
            max(low, 0.8*pref),
            min(high, 1.2*pref)
        )

    else:
        alpha = rng.uniform(
            max(low, 0.85*high), high
        )

    n = noises[name]

    if len(n) < len(x):
        n = np.tile(
            n, math.ceil(len(x)/len(n))
        )

    start = rng.randint(0, len(n)-len(x))
    n = n[start:start+len(x)].copy()

    n *= alpha*rms(x)/max(rms(n), 1e-8)

    y = x + n

    peak = max(
        np.max(np.abs(x)),
        np.max(np.abs(n)),
        np.max(np.abs(y)),
        1e-8
    )

    y *= min(1.0, 0.99/peak)

    return y.astype(np.float32), level, name, alpha

# ================= MEMORY =================

def swap_mb():
    s = subprocess.check_output(
        ["sysctl", "-n", "vm.swapusage"],
        text=True
    )

    m = re.search(r"used\s*=\s*([\d.]+)([MG])", s)

    if not m:
        raise RuntimeError("Cannot read swap: " + s)

    value = float(m.group(1))

    return value * (1024 if m.group(2) == "G" else 1)

def clear_memory():
    gc.collect()
    torch.mps.empty_cache()

def check_memory():
    swap = swap_mb()

    if swap >= SWAP_LIMIT:
        print(f"SAFE RESTART | Swap={swap:.1f} MB", flush=True)
        sys.exit(75)

# ================= FORWARD =================

def forward_audio(audio):
    length = len(audio)

    # Official ModelScope normalization
    audio_norm = type(p).preprocess.__globals__["audio_norm"]

    audio = audio_norm(
        np.asarray(audio, dtype=np.float64).copy()
    ).astype(np.float32)

    # Official ModelScope padding
    window = 16000
    stride = 12000

    if length < window:
        padding = window - length

    elif length < window + stride:
        padding = window + stride - length

    elif (length - window) % stride != 0:
        padding = length - (length - window) // stride * stride

    else:
        padding = 0

    x = torch.from_numpy(
        np.ascontiguousarray(audio)
    ).unsqueeze(0)

    x = F.pad(x, (0, padding)).to(device)

    y = frcrn(x)[4]

    length = min(length, y.shape[-1])
    y = y[:, :length]

    lengths = torch.tensor([length])

    mel, ml = raw_forward(
        feat, y.cpu(), lengths
    )

    enc, el = asr.encoder(
        audio_signal=mel.to(device),
        length=ml.to(device)
    )

    lp = asr.ctc_decoder(
        encoder_output=enc
    )

    return lp, el


def train_loss(audio, text):
    lp, el = forward_audio(audio)

    ids = asr.tokenizer.text_to_ids(text)

    if not ids:
        return None

    required = len(ids) + sum(
        a == b for a, b in zip(ids, ids[1:])
    )

    if required > int(el[0].item()):
        return None

    targets = torch.tensor(ids, dtype=torch.long)
    tl = torch.tensor([len(ids)])

    loss = F.ctc_loss(
        lp.transpose(0, 1).float().cpu(),
        targets,
        el.cpu(),
        tl,
        blank=lp.shape[-1]-1,
        reduction="mean",
        zero_infinity=False
    )

    if not torch.isfinite(loss).item():
        raise RuntimeError("Nonfinite CTC loss")

    return loss

# ================= VALIDATION =================

def normalize(text):
    text = unicodedata.normalize("NFC", text.lower())

    text = "".join(
        c for c in text
        if not unicodedata.category(c).startswith("P")
    )

    return " ".join(text.split())

def decode(lp, el):
    ids = lp[0, :int(el[0].item())].argmax(-1)
    ids = ids.detach().cpu().tolist()

    blank = lp.shape[-1]-1
    out = []
    prev = None

    for i in ids:
        if i != prev and i != blank:
            out.append(i)
        prev = i

    return asr.tokenizer.ids_to_text(out)

@torch.no_grad()
def validate(step):
    print(f"\nVALIDATION | STEP {step}", flush=True)

    clear_memory()

    groups = {
        k: [[], []]
        for k in ["all", "clean", "weak", "medium", "strong"]
    }

    progress = ROOT / f"val_progress_{step}.json"
    start = 0

    if progress.exists():
        saved = json.loads(progress.read_text())
        groups = saved["groups"]
        start = saved["next_index"]
        print(f"RESUMING VALIDATION {start}/500", flush=True)

    for i in range(start, len(val_rows)):
        r = val_rows[i]
        check_memory()

        x = read_audio(VAL_DIR / r["path"])

        lp, el = forward_audio(x)

        hyp = normalize(decode(lp, el))
        ref = normalize(r["text"])

        for key in ["all", r["level"]]:
            groups[key][0].append(ref)
            groups[key][1].append(hyp)

        tmp = progress.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "groups": groups,
            "next_index": i+1
        }, ensure_ascii=False))
        os.replace(tmp, progress)

        del lp, el, x

        torch.mps.synchronize()
        clear_memory()

        if (i+1) % 25 == 0:
            print(
                f"Validation {i+1}/{len(val_rows)}",
                flush=True
            )

    result = {"step": step}

    for key, (refs, hyps) in groups.items():
        w = 100*wer(refs, hyps)

        c = 100*cer(
            [x.replace(" ", "") for x in refs],
            [x.replace(" ", "") for x in hyps]
        )

        result[key] = {
            "WER": round(w, 4),
            "CER": round(c, 4)
        }

        print(
            f"{key:8s} | WER={w:.3f}% | CER={c:.3f}%",
            flush=True
        )

    with open(ROOT / "validation.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    clear_memory()

    return result["all"]["WER"]

# ================= CHECKPOINT =================

def save_checkpoint(path, epoch, index, step, best):
    state = {
        "model": frcrn.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "index": index,
        "step": step,
        "best_wer": best,
        "torch_rng": torch.get_rng_state()
    }

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

    print("Saved:", path.name, flush=True)

epoch_start = 0
index_start = 0
step = 0
best_wer = float("inf")

if LAST.exists():
    ck = torch.load(
        LAST,
        map_location="cpu",
        weights_only=False
    )

    frcrn.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])

    epoch_start = ck["epoch"]
    index_start = ck["index"]
    step = ck["step"]
    best_wer = ck["best_wer"]

    torch.set_rng_state(ck["torch_rng"])

    del ck

    print(
        f"RESUME | Epoch={epoch_start+1} "
        f"| Index={index_start} | Step={step}",
        flush=True
    )

else:
    best_wer = validate(0)

    save_checkpoint(BEST, 0, 0, 0, best_wer)
    save_checkpoint(LAST, 0, 0, 0, best_wer)

# Resume unfinished validation
if LAST.exists() and step > 0 and (step - 120) % VAL_EVERY == 0:
    current_wer = validate(step)

    if current_wer < best_wer:
        best_wer = current_wer
        save_checkpoint(
            BEST, epoch_start, index_start,
            step, best_wer
        )

    save_checkpoint(
        LAST, epoch_start, index_start,
        step, best_wer
    )


# ================= PROGRESS =================

CLOCK_FILE = ROOT / "training_started.txt"

if not CLOCK_FILE.exists():
    CLOCK_FILE.write_text(str(time.time()))

RUN_STARTED = float(CLOCK_FILE.read_text())

def fmt_time(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"

def show_progress(epoch, index, step, duration):
    elapsed = time.time() - RUN_STARTED

    stats_file = ROOT / "timing.json"

    if stats_file.exists():
        stats = json.loads(stats_file.read_text())
    else:
        stats = {"seconds": 0.0, "count": 0}

    stats["seconds"] += duration
    stats["count"] += 1

    tmp = stats_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats))
    os.replace(tmp, stats_file)

    done = epoch * len(rows) + index + 1
    total = EPOCHS * len(rows)
    remaining = max(0, total - done)

    avg = stats["seconds"] / stats["count"]
    eta = remaining * avg

    if (index+1) % ACCUM != 0:
        return

    print(
        f"Audio={index+1}/{len(rows)} | "
        f"Swap={swap_mb():.0f}MB | "
        f"PROGRESS={100*done/total:.2f}% | "
        f"Elapsed={fmt_time(elapsed)} | "
        f"Train ETA={fmt_time(eta)} | "
        f"Next validation={VAL_EVERY-(step - 120) % VAL_EVERY} steps",
        flush=True
    )


# ================= TRAINING =================

optimizer.zero_grad(set_to_none=True)

for epoch in range(epoch_start, EPOCHS):
    order = list(range(len(rows)))
    random.Random(SEED + epoch).shuffle(order)

    start_index = index_start if epoch == epoch_start else 0

    count = 0
    running_loss = 0.0

    for index in range(start_index, len(order)):
        check_memory()

        t0 = time.perf_counter()

        r = rows[order[index]]

        rng = random.Random(
            SEED + epoch*len(rows) + index
        )

        x = read_audio(r["path"])
        x, level, noise, alpha = augment(x, rng)

        loss = train_loss(x, r["text"])

        if loss is not None:
            (loss / ACCUM).backward()

            running_loss += loss.item()
            count += 1

            loss_value = loss.item()
            del loss

            pass

        else:
            print(
                f"Skipped invalid CTC alignment: {index+1}",
                flush=True
            )

        del x

        show_progress(epoch, index, step, time.perf_counter()-t0)
        last_audio = index+1 == len(order)

        if count == ACCUM or (last_audio and count > 0):

            if count < ACCUM:
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(ACCUM/count)

            norm = torch.nn.utils.clip_grad_norm_(
                params,
                max_norm=1.0,
                error_if_nonfinite=True
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1

            print(
                f"OPTIMIZER STEP={step} "
                f"| MeanLoss={running_loss/count:.4f} "
                f"| Grad={norm.item():.4f} "
                f"| LR={optimizer.param_groups[0]['lr']}",
                flush=True
            )

            count = 0
            running_loss = 0.0

            clear_memory()

            if step % SAVE_EVERY == 0:
                save_checkpoint(
                    LAST, epoch, index+1,
                    step, best_wer
                )

            if (step - 120) % VAL_EVERY == 0:
                current_wer = validate(step)

                if current_wer < best_wer:
                    best_wer = current_wer

                    save_checkpoint(
                        BEST, epoch, index+1,
                        step, best_wer
                    )

                save_checkpoint(
                    LAST, epoch, index+1,
                    step, best_wer
                )

            if step % RESTART_EVERY == 0:
                save_checkpoint(
                    LAST, epoch, index+1,
                    step, best_wer
                )
                print("PERIODIC SAFE RESTART", flush=True)
                sys.exit(75)

        if (index+1) % 8 == 0:
            clear_memory()

        check_memory()

    current_wer = validate(step)

    if current_wer < best_wer:
        best_wer = current_wer

        save_checkpoint(
            BEST, epoch+1, 0,
            step, best_wer
        )

    save_checkpoint(
        LAST, epoch+1, 0,
        step, best_wer
    )

print("TRAINING COMPLETED", flush=True)
