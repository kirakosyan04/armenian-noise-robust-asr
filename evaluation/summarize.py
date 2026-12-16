"""Recompute corpus-level WER/CER from evaluation JSONL predictions."""
import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path
from jiwer import wer, cer


def normalize(text):
    text = unicodedata.normalize("NFC", text.lower())
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(text.split())


def summarize(rows):
    for level in ("all", "clean", "weak", "medium", "strong"):
        group = rows if level == "all" else [r for r in rows if r["level"] == level]
        if not group:
            continue
        refs = [normalize(r["reference"]) for r in group]
        base = [normalize(r["baseline"]) for r in group]
        ours = [normalize(r["improved"]) for r in group]
        bw, ow = 100 * wer(refs, base), 100 * wer(refs, ours)
        rc, bc, oc = ([s.replace(" ", "") for s in texts] for texts in (refs, base, ours))
        bcer, ocer = 100 * cer(rc, bc), 100 * cer(rc, oc)
        yield {"Level": level, "Count": len(group), "Fast WER": bw, "Our WER": ow,
               "WER Gain": bw-ow, "Fast CER": bcer, "Our CER": ocer, "CER Gain": bcer-ocer}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--expected", type=Path)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.results.read_text().splitlines() if s.strip()]
    actual = list(summarize(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(actual[0]))
    writer.writeheader()
    writer.writerows(actual)
    if a.expected:
        with a.expected.open() as f:
            expected = {r["Level"]: r for r in csv.DictReader(f)}
        ok = set(expected) == {r["Level"] for r in actual}
        for r in actual:
            for k, v in r.items():
                if k != "Level" and (r["Level"] not in expected or abs(v-float(expected[r["Level"]][k])) > 1e-7):
                    print(f"Mismatch: {r['Level']} {k}", file=sys.stderr)
                    ok = False
        if not ok:
            raise SystemExit("Corpus aggregation does not match saved summary")
        print("CORPUS METRICS VERIFIED", file=sys.stderr)


if __name__ == "__main__":
    main()
