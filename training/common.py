from huggingface_hub import hf_hub_download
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

ROOT = Path(os.environ.get("ASR_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))).expanduser().resolve()
EVAL_ONLY = os.environ.get("ASR_EVALUATION_ONLY") == "1"
NOISE_DIR = Path(os.environ.get("ASR_NOISE_DIR", str(ROOT / "noises"))).expanduser().resolve()
VAL_DIR = ROOT / "FRCRN_Validation_500"
CKPT_DIR = ROOT / "checkpoints"

if not EVAL_ONLY:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

LAST = CKPT_DIR / "last.pt"
BEST = CKPT_DIR / "best.pt"

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

default_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
device = torch.device(os.environ.get("ASR_DEVICE", default_device))

# ================= MODELS =================

p = pipeline(
    Tasks.acoustic_noise_suppression,
    model="iic/speech_frcrn_ans_cirm_16k",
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
    hf_hub_download(
        repo_id="nvidia/stt_hy_fastconformer_hybrid_large_pc",
        filename="stt_hy_fastconformer_hybrid_large_pc.nemo",
        revision="353b40909f02cf5b74a577294822d8c73fbb1ca1",
    ),
    map_location="cpu"
).eval()

asr.requires_grad_(False)
asr.encoder.to(device)
asr.ctc_decoder.to(device)

feat = asr.preprocessor.featurizer.cpu()
feat.use_grads = True

raw_forward = inspect.unwrap(type(feat).forward)

optimizer = None if EVAL_ONLY else torch.optim.AdamW(params, lr=LR)

# ================= DATA =================

rows = []
val_rows = []
if not EVAL_ONLY:
    with open(ROOT / "train.jsonl", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    with open(VAL_DIR / "val.jsonl", encoding="utf-8") as f:
        val_rows = [json.loads(x) for x in f if x.strip()]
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
    # The original swap safeguard is specific to macOS/MPS.
    if sys.platform != "darwin" or device.type != "mps":
        return 0.0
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
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def sync_device():
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)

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

        sync_device()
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

