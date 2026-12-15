"""Score recipes generated from the ingredient lists of detection test images."""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "detection"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from class_map import clean_name

import recipe_model

# Decoding settings to compare
SETTINGS = {
    "greedy": dict(beam_size=1, dedup=False),
    "beam5": dict(beam_size=5, dedup=False),
    "beam5_dedup": dict(beam_size=5, dedup=True),
}


def test_ingredient_sets(ndjson, leaked_file):
    """Unique clean ingredient names per test image, skipping leaked images."""
    leaked = set(Path(leaked_file).read_text().split())
    lines = [json.loads(l) for l in open(ndjson)]
    raw = lines[0]["class_names"]
    sets = []
    for r in lines[1:]:
        if r["split"] != "test" or r["file"] in leaked:
            continue
        names = {clean_name(raw[str(int(b[0]))]) for b in r["annotations"].get("boxes", [])}
        names.discard(None)
        if names:
            sets.append((r["file"], sorted(names)))
    return sets


def repeats(recipe):
    """Number of back-to-back repeats in a list, e.g. 'shrimp, shrimp' or 'apple juice, apple juice'."""
    text = recipe.replace(" ,", ",")
    return len(re.findall(r"\b(\w+(?: \w+)?)(?=, \1\b)", text))


def write_summary(rows, n_images, out):
    """Write the summary table for the scored rows."""
    scored = [r for r in rows if int(r["n_known"])]
    lines = [f"Ingredient sets: {len(rows)} (from {n_images} clean test images); in recipe vocabulary: "
             f"{sum(int(r['n_known']) for r in rows)}/{sum(int(r['n']) for r in rows)} ingredients",
             "", "| Decoding | Mean coverage | Sets with coverage >= 75% | Mean repeats | Mean steps |",
             "|---|---|---|---|---|"]
    for name in SETTINGS:
        cov = [float(r[f"{name}_coverage"]) for r in scored]
        rep = [repeats(r[f"{name}_recipe"]) for r in scored]
        steps = [r[f"{name}_recipe"].count("\n") + 1 for r in scored]
        lines.append(f"| {name} | {sum(cov) / len(cov):.3f} | {sum(c >= 0.75 for c in cov) / len(cov):.1%} | "
                     f"{sum(rep) / len(rep):.2f} | {sum(steps) / len(steps):.1f} |")
    (out / "pipeline_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=100, help="number of images to sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ndjson", default=str(REPO_ROOT / "ingredients.ndjson"))
    p.add_argument("--leaked", default=str(REPO_ROOT / "detection/results/leaked_test_images.txt"))
    p.add_argument("--out", default=str(REPO_ROOT / "demo/results"))
    p.add_argument("--rescore", action="store_true", help="only rescore the saved pipeline_samples.csv")
    args = p.parse_args()

    sets = test_ingredient_sets(args.ndjson, args.leaked)
    out = Path(args.out)
    if args.rescore:
        with open(out / "pipeline_samples.csv") as f:
            write_summary(list(csv.DictReader(f)), len(sets), out)
        return

    unique = sorted({tuple(s) for _, s in sets})
    random.Random(args.seed).shuffle(unique)
    sample = unique[:args.n]
    out.mkdir(parents=True, exist_ok=True)

    # Generate and score each ingredient set
    rows = []
    for i, ingredients in enumerate(sample):
        known = recipe_model.known_ingredients(list(ingredients))
        row = {"ingredients": ", ".join(ingredients), "n": len(ingredients), "n_known": len(known)}
        for name, kw in SETTINGS.items():
            start = time.time()
            recipe = recipe_model.generate(known, **kw) if known else ""
            row[f"{name}_seconds"] = round(time.time() - start, 2)
            row[f"{name}_coverage"] = round(recipe_model.coverage(known, recipe), 3) if known else ""
            row[f"{name}_recipe"] = recipe
        rows.append(row)
        print(i + 1, row["ingredients"], {k: row[f"{k}_coverage"] for k in SETTINGS}, flush=True)

    with open(out / "pipeline_samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    write_summary(rows, len(sets), out)


if __name__ == "__main__":
    main()
