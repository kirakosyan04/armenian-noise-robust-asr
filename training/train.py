"""Historical training procedure, adapted for configurable paths and devices."""
import os
import sys
import time
import json
import random
import torch

os.environ.pop("ASR_EVALUATION_ONLY", None)
from training.common import (
    ROOT, LAST, BEST, EPOCHS, ACCUM, SEED, SAVE_EVERY, VAL_EVERY,
    RESTART_EVERY, rows, frcrn, optimizer, params, validate,
    save_checkpoint, read_audio, augment, train_loss, check_memory,
    clear_memory, swap_mb,
)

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

        x = read_audio(ROOT / r["path"])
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
