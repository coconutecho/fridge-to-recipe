"""Evaluate YOLO weights and save overall and per-class metrics."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO_ROOT / "runs/trainingrun_1/weights/best.pt"))
    p.add_argument("--data", default=str(REPO_ROOT / "ingredients_local.yaml"))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--tag", default=None, help="name used in output files (default: run folder name)")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=str(HERE / "results"), help="where the CSVs are written")
    args = p.parse_args()

    from ultralytics import YOLO

    tag = args.tag or Path(args.weights).resolve().parent.parent.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    kwargs = dict(data=args.data, split=args.split, imgsz=args.imgsz, plots=True,
                  project=str(out_dir / "val_runs"), name=f"{tag}_{args.split}", exist_ok=True)
    if args.device is not None:
        kwargs["device"] = args.device
    m = model.val(**kwargs)

    box = m.box
    overall = {"tag": tag, "split": args.split,
               "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
               "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4)}
    with open(out_dir / f"{tag}_{args.split}_overall.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(overall))
        w.writeheader()
        w.writerow(overall)

    # Per-class AP
    counts = getattr(m, "nt_per_class", None)
    rows = []
    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        rows.append({
            "class_id": c, "name": m.names[c],
            "instances": int(counts[c]) if counts is not None else "",
            "AP50": round(float(box.ap50[i]), 4), "AP50-95": round(float(box.ap[i]), 4),
        })
    rows.sort(key=lambda r: r["AP50-95"])
    with open(out_dir / f"{tag}_{args.split}_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_id", "name", "instances", "AP50", "AP50-95"])
        w.writeheader()
        w.writerows(rows)

    print("\nOverall:", overall)
    print("\n10 worst classes:")
    for r in rows[:10]:
        print(f"  {r['name']:<16} n={r['instances']:<5} AP50={r['AP50']:.3f}  AP50-95={r['AP50-95']:.3f}")
    print(f"\nSaved CSVs to {out_dir}")


if __name__ == "__main__":
    main()
