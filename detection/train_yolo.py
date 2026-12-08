"""Train YOLO26 on the ingredients dataset and log results to a CSV."""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS_CSV = HERE / "results" / "experiments.csv"

# Augmentation presets
AUG_PRESETS = {
    "baseline": {},
    "rotation": {"degrees": 15.0},
    "occlusion": {"cutmix": 0.5},
    "no_mosaic": {"mosaic": 0.0},
    "hsv_strong": {"hsv_h": 0.03, "hsv_s": 0.9, "hsv_v": 0.6},
    "all": {"degrees": 15.0, "cutmix": 0.5, "hsv_h": 0.03, "hsv_s": 0.9, "hsv_v": 0.6},
}

CSV_FIELDS = [
    "timestamp", "name", "model", "epochs", "imgsz", "batch", "optimizer", "lr0", "aug",
    "extra_train", "mAP50", "mAP50-95", "precision", "recall", "minutes", "save_dir",
]


def make_data_yaml_with_extra(data_yaml, extra_dir, out_dir):
    """Write a data yaml with an extra training folder."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = Path(cfg.get("path", "."))
    train = cfg["train"] if isinstance(cfg["train"], list) else [cfg["train"]]
    cfg["train"] = [str(base / t) for t in train] + [str(Path(extra_dir).resolve())]
    cfg["val"] = str(base / cfg["val"])
    if "test" in cfg:
        cfg["test"] = str(base / cfg["test"])
    cfg.pop("path", None)
    out = Path(out_dir) / "data_with_extra.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.dump(cfg, f, sort_keys=False)
    return str(out)


def append_result(row, csv_path=None):
    csv_path = Path(csv_path or RESULTS_CSV)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run name (folder under --project)")
    p.add_argument("--model", default="yolo26n.pt", help="yolo26n.pt, yolo26s.pt, or a .pt to continue from")
    p.add_argument("--data", default=str(REPO_ROOT / "ingredients_local.yaml"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--optimizer", default="AdamW", help="auto ignores --lr0")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--aug", default="baseline",
                   help="preset name, or several joined with commas, e.g. rotation,occlusion. "
                        f"Presets: {', '.join(AUG_PRESETS)}")
    p.add_argument("--extra-train", default=None, help="extra images dir (e.g. synthetic) added to train")
    p.add_argument("--project", default="/content/runs", help="where run folders are saved")
    p.add_argument("--device", default=None, help="'0' for GPU, 'cpu', 'mps'; default = auto")
    p.add_argument("--fraction", type=float, default=1.0, help="use a fraction of train data (quick tests)")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-csv", default=str(RESULTS_CSV), help="CSV to append the result row to")
    p.add_argument("--resume", action="store_true",
                   help="if <project>/<name>/weights/last.pt exists, continue that run instead of starting over")
    args = p.parse_args()

    aug_names = [a.strip() for a in args.aug.split(",") if a.strip()]
    for a in aug_names:
        if a not in AUG_PRESETS:
            p.error(f"unknown aug preset {a!r}; choose from {list(AUG_PRESETS)}")
    aug_kwargs = {}
    for a in aug_names:
        aug_kwargs.update(AUG_PRESETS[a])

    from ultralytics import YOLO, settings
    settings.update({"wandb": bool(args.wandb)})

    data = args.data
    if args.extra_train:
        data = make_data_yaml_with_extra(args.data, args.extra_train, Path(args.project) / args.name)

    train_kwargs = dict(
        data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        optimizer=args.optimizer, lr0=args.lr0, momentum=0.9, warmup_bias_lr=0.0, project=args.project, name=args.name, seed=args.seed,
        fraction=args.fraction, exist_ok=True, **aug_kwargs,
    )
    if args.device is not None:
        train_kwargs["device"] = args.device
    print("Training with:", train_kwargs)

    start = time.time()
    last = Path(args.project) / args.name / "weights" / "last.pt"
    if args.resume and last.exists():
        import torch
        finished = torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is None
        if finished:
            results = YOLO(str(last.with_name("best.pt"))).val(data=data, imgsz=args.imgsz, device=args.device)
        else:
            print(f"Resuming interrupted run from {last}")
            results = YOLO(str(last)).train(resume=True)
    else:
        results = YOLO(args.model).train(**train_kwargs)
    minutes = (time.time() - start) / 60

    # Log validation metrics
    box = results.box
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "name": args.name, "model": args.model, "epochs": args.epochs,
        "imgsz": args.imgsz, "batch": args.batch, "optimizer": args.optimizer, "lr0": args.lr0, "aug": args.aug,
        "extra_train": args.extra_train or "",
        "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
        "minutes": round(minutes, 1), "save_dir": str(last.parent.parent),
    }
    append_result(row, args.results_csv)
    print("\nResult row:", row)
    print(f"Appended to {args.results_csv}")


if __name__ == "__main__":
    main()
