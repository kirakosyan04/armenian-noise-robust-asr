import os
import ast
import sys
import time
import json
import random
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path.home() / "FRCRN_Training"
TEST_DIR = ROOT / "Final_Test"

RESULTS = TEST_DIR / "results_800.jsonl"
MANIFEST = TEST_DIR / "test_manifest_800.jsonl"

test_rows = [
    json.loads(line)
    for line in open(MANIFEST)
]

done = set()

if RESULTS.exists():
    with open(RESULTS) as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["id"])

print(f"Already completed: {len(done)}/800", flush=True)

if len(done) == len(test_rows):
    sys.exit(0)

source = (ROOT / "train.py").read_text()
tree = ast.parse(source)

cut = next(
    node.lineno
    for node in tree.body
    if isinstance(node, ast.If)
    and ast.unparse(node.test) == "LAST.exists()"
)

prefix = "\n".join(source.splitlines()[:cut-1])

exec(compile(prefix, "evaluation_setup", "exec"))

checkpoint = torch.load(
    TEST_DIR / "frcrn_step270.pt",
    map_location="cpu",
    weights_only=False
)

assert checkpoint["step"] == 270

frcrn.load_state_dict(checkpoint["model"])
frcrn.eval()
asr.eval()

frcrn.requires_grad_(False)
asr.requires_grad_(False)

print("Model step:", checkpoint["step"], flush=True)

del checkpoint
del optimizer

clear_memory()


@torch.inference_mode()
def predict_fast(audio):

    x = torch.from_numpy(
        np.asarray(audio, dtype=np.float32)
    ).unsqueeze(0)

    lengths = torch.tensor([x.shape[-1]])

    mel, ml = raw_forward(feat, x, lengths)

    enc, el = asr.encoder(
        audio_signal=mel.to(device),
        length=ml.to(device)
    )

    lp = asr.ctc_decoder(encoder_output=enc)

    return decode(lp, el)


@torch.inference_mode()
def predict_our_model(audio):

    lp, el = forward_audio(audio)

    return decode(lp, el)


def make_test_audio(row):

    x = read_audio(row["path"])
    level = row["level"]

    if level == "clean":
        return x, x.copy(), "none", 0.0

    rng = random.Random(2027 + row["id"])

    name = rng.choice(sorted(NOISE_CONFIG))

    low, preferred, high = NOISE_CONFIG[name]

    if level == "weak":

        alpha = rng.uniform(0.1 * low, low)

    elif level == "medium":

        alpha = rng.uniform(
            max(low, 0.8 * preferred),
            min(high, 1.2 * preferred)
        )

    else:

        alpha = rng.uniform(
            max(low, 0.85 * high),
            high
        )

    n = noises[name]

    if len(n) < len(x):

        n = np.tile(
            n,
            int(np.ceil(len(x) / len(n)))
        )

    start = rng.randint(0, len(n) - len(x))

    n = n[start:start + len(x)].copy()

    n = n * alpha * rms(x) / rms(n)

    y = x + n

    peak = max(
        np.max(np.abs(x)),
        np.max(np.abs(n)),
        np.max(np.abs(y)),
        1e-8
    )

    gain = min(1.0, 0.99 / peak)

    return (
        (x * gain).astype(np.float32),
        (y * gain).astype(np.float32),
        name,
        alpha
    )


RESTART_EVERY = 30
MAX_SWAP = 1800

processed = 0
start_time = time.time()

for row in test_rows:

    if row["id"] in done:
        continue

    if swap_mb() >= MAX_SWAP:

        print("SAFE RESTART: High swap", flush=True)
        sys.exit(75)

    clean, noisy, noise_name, alpha = make_test_audio(row)

    baseline = predict_fast(noisy)
    improved = predict_our_model(noisy)

    ref = normalize(row["text"])
    base = normalize(baseline)
    ours = normalize(improved)

    result = {
        "id": row["id"],
        "path": row["path"],
        "level": row["level"],
        "noise": noise_name,
        "alpha": alpha,
        "reference": row["text"],
        "baseline": baseline,
        "improved": improved,
        "baseline_wer": 100 * wer(ref, base),
        "improved_wer": 100 * wer(ref, ours),
        "baseline_cer": 100 * cer(
            ref.replace(" ", ""),
            base.replace(" ", "")
        ),
        "improved_cer": 100 * cer(
            ref.replace(" ", ""),
            ours.replace(" ", "")
        )
    }

    with open(RESULTS, "a") as f:

        f.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

        f.flush()
        os.fsync(f.fileno())

    done.add(row["id"])
    processed += 1

    del clean, noisy

    torch.mps.synchronize()
    clear_memory()

    elapsed = time.time() - start_time

    speed = elapsed / processed

    remaining = (800 - len(done)) * speed / 60

    print(
        f"{len(done)}/800 | "
        f"Swap: {swap_mb():.0f} MB | "
        f"Speed: {speed:.2f} s/audio | "
        f"ETA: {remaining:.1f} min",
        flush=True
    )

    if len(done) == len(test_rows):
        break

    if processed >= RESTART_EVERY:

        print("PLANNED RESTART", flush=True)
        sys.exit(75)

print("EVALUATION COMPLETED", flush=True)

