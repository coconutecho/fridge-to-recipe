"""Run tuning, augmentation, final training and test evaluation."""
import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from train_yolo import append_result

BASELINE = REPO_ROOT / "runs" / "trainingrun_1"
BASELINE_LR = 7.5e-05
# Minimum mAP50-95 gain for an augmentation to be kept
NOISE = 0.003


def read_rows(csv_path):
    if not csv_path.exists():
        return {}
    with open(csv_path) as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def score(rows, name):
    return float(rows[name]["mAP50-95"]) if name in rows else 0.0


def add_baseline_row(csv_path):
    """Add the trainingrun_1 baseline to the results table."""
    if "trainingrun_1" in read_rows(csv_path):
        return
    with open(BASELINE / "results.csv") as f:
        epochs = list(csv.DictReader(f))
    best = max(epochs, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    append_result({
        "timestamp": "", "name": "trainingrun_1", "model": "yolo26n.pt", "epochs": 20,
        "imgsz": 640, "batch": 16, "optimizer": "AdamW", "lr0": BASELINE_LR, "aug": "baseline",
        "extra_train": "",
        "mAP50": round(float(best["metrics/mAP50(B)"]), 4),
        "mAP50-95": round(float(best["metrics/mAP50-95(B)"]), 4),
        "precision": round(float(best["metrics/precision(B)"]), 4),
        "recall": round(float(best["metrics/recall(B)"]), 4),
        "minutes": round(float(epochs[-1]["time"]) / 60, 1),
        "save_dir": str(BASELINE),
    }, csv_path)


def train(name, args, csv_path, project, model="yolo26n.pt", imgsz=640, lr0=BASELINE_LR,
          aug="baseline", epochs=None):
    epochs = epochs or args.epochs
    if name in read_rows(csv_path):
        print(f"--- {name}: already done, skipping")
        return
    print(f"\n===== {name}: model={model} imgsz={imgsz} lr0={lr0} aug={aug} epochs={epochs} =====", flush=True)
    cmd = [sys.executable, str(HERE / "train_yolo.py"), "--name", name, "--model", model,
           "--data", args.data, "--epochs", str(epochs), "--imgsz", str(imgsz), "--lr0", str(lr0),
           "--aug", aug, "--batch", str(args.batch), "--project", str(project),
           "--results-csv", str(csv_path), "--resume"]
    if args.device:
        cmd += ["--device", args.device]
    subprocess.run(cmd, check=True)


def evaluate(weights, tag, imgsz, args, out_dir):
    if (out_dir / f"{tag}_test_overall.csv").exists():
        print(f"--- test eval {tag}: already done, skipping")
        return
    cmd = [sys.executable, str(HERE / "eval_yolo.py"), "--weights", str(weights), "--data", args.data,
           "--split", "test", "--imgsz", str(imgsz), "--tag", tag, "--out-dir", str(out_dir)]
    if args.device:
        cmd += ["--device", args.device]
    subprocess.run(cmd, check=True)


def minutes_per_epoch(rows, name):
    return float(rows[name]["minutes"]) / float(rows[name]["epochs"])


def write_summary(csv_path, out_dir, best_name, helped):
    """Write the results table and comparison chart."""
    rows = list(read_rows(csv_path).values())
    cols = ["name", "model", "imgsz", "lr0", "aug", "epochs", "mAP50", "mAP50-95", "precision", "recall", "minutes"]
    lines = ["# Detection results", "", "## Validation", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    lines += ["", f"Selected model: {best_name}", f"Augmentations kept: {', '.join(helped) or 'none'}", "",
              "## Test", "", "| Model | mAP50 | mAP50-95 | Precision | Recall |", "|---|---|---|---|---|"]
    for tag in ["baseline", "selected"]:
        with open(out_dir / f"{tag}_test_overall.csv") as f:
            t = next(csv.DictReader(f))
        lines.append(f"| {tag} | {t['mAP50']} | {t['mAP50-95']} | {t['precision']} | {t['recall']} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Comparison chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["name"] for r in rows]
    plt.figure(figsize=(9, 4))
    bars = plt.bar(names, [float(r["mAP50-95"]) for r in rows],
                   color=["#888888" if n == "trainingrun_1" else "#3a6ea5" for n in names])
    plt.bar_label(bars, fmt="%.3f", fontsize=8)
    plt.ylabel("Validation mAP50-95")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "experiments_map.png", dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="folder for runs and results")
    p.add_argument("--data", default=str(REPO_ROOT / "ingredients_local.yaml"))
    p.add_argument("--hours", type=float, default=2.25, help="time budget; optional runs are skipped to fit")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--final-epochs", type=int, default=30)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    start = time.time()
    project = Path(args.out) / "runs"
    out_dir = Path(args.out) / "results"
    csv_path = out_dir / "experiments.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    add_baseline_row(csv_path)

    # Learning rate
    train("tune_lr001", args, csv_path, project, lr0=0.001)
    rows = read_rows(csv_path)
    ref = "tune_lr001" if score(rows, "tune_lr001") > score(rows, "trainingrun_1") else "trainingrun_1"
    best_lr = 0.001 if ref == "tune_lr001" else BASELINE_LR

    # Model size
    train("tune_s640", args, csv_path, project, model="yolo26s.pt", lr0=best_lr)
    rows = read_rows(csv_path)
    best_model = "yolo26s.pt" if score(rows, "tune_s640") > score(rows, ref) else "yolo26n.pt"

    # Augmentation and image size
    n_epoch = minutes_per_epoch(rows, "tune_lr001")
    final_epoch = minutes_per_epoch(rows, "tune_s640") if best_model == "yolo26s.pt" else n_epoch
    optional = [("aug_rotation", {"aug": "rotation"}), ("aug_occlusion", {"aug": "occlusion"}),
                ("tune_n800", {"imgsz": 800}), ("aug_hsv_strong", {"aug": "hsv_strong"}),
                ("aug_no_mosaic", {"aug": "no_mosaic"})]
    for name, config in optional:
        rows = read_rows(csv_path)
        use_800 = score(rows, "tune_n800") > score(rows, ref) or name == "tune_n800"
        scale = 1.5 if use_800 else 1.0
        run_minutes = args.epochs * n_epoch * (1.5 if "imgsz" in config else 1.0)
        needed = run_minutes + args.final_epochs * final_epoch * scale
        if name not in rows and (time.time() - start) / 60 + needed > args.hours * 60:
            print(f"--- {name}: skipped to stay within {args.hours} hours")
            continue
        train(name, args, csv_path, project, lr0=best_lr, **config)

    # Final run
    rows = read_rows(csv_path)
    best_imgsz = 800 if score(rows, "tune_n800") > score(rows, ref) else 640
    helped = [c["aug"] for n, c in optional if "aug" in c and score(rows, n) > score(rows, ref) + NOISE]
    train("final", args, csv_path, project, model=best_model, imgsz=best_imgsz, lr0=best_lr,
          aug=",".join(helped) or "baseline", epochs=args.final_epochs)

    # Test evaluation
    rows = read_rows(csv_path)
    best_name = max(rows, key=lambda n: score(rows, n))
    folder = BASELINE if best_name == "trainingrun_1" else project / best_name
    evaluate(BASELINE / "weights" / "best.pt", "baseline", 640, args, out_dir)
    evaluate(folder / "weights" / "best.pt", "selected", rows[best_name]["imgsz"], args, out_dir)
    shutil.copy(folder / "weights" / "best.pt", out_dir / "final_best.pt")
    write_summary(csv_path, out_dir, best_name, helped)
    print(f"\nALL DONE. Results in {out_dir}")


if __name__ == "__main__":
    main()
