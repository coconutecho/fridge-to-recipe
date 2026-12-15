"""Make an end-to-end example: ground truth vs detections, and the generated recipe."""
import argparse
import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "detection"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from class_map import clean_name, load_raw_names
from detect import DEFAULT_WEIGHTS, detections, save_annotated

import recipe_model


def ground_truth(image, ndjson, labels):
    """Return [(clean name, x, y, w, h)] from a YOLO label file or the dataset ndjson."""
    names = load_raw_names()
    if labels:
        rows = [line.split() for line in Path(labels).read_text().splitlines() if line.strip()]
    else:
        rows = []
        with open(ndjson) as f:
            for line in f:
                r = json.loads(line)
                if r.get("file") == Path(image).name:
                    rows = r["annotations"].get("boxes", [])
                    break
    boxes = [(clean_name(names[int(r[0])]), *map(float, r[1:5])) for r in rows]
    return [b for b in boxes if b[0] is not None]


def draw_boxes(image, boxes, out_path):
    """Draw labelled ground-truth boxes."""
    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    for name, x, y, bw, bh in boxes:
        p1 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
        p2 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
        cv2.rectangle(img, p1, p2, (0, 200, 0), 2)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(p1[1], th + 6)
        cv2.rectangle(img, (p1[0], top - th - 6), (p1[0] + tw + 4, top), (0, 200, 0), -1)
        cv2.putText(img, name, (p1[0] + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), img)


def side_by_side(left, right, out_path):
    """Put two images next to each other at the same height."""
    a, b = cv2.imread(str(left)), cv2.imread(str(right))
    b = cv2.resize(b, (int(b.shape[1] * a.shape[0] / b.shape[0]), a.shape[0]))
    gap = 255 * (a[:, :12] * 0 + 1)
    cv2.imwrite(str(out_path), cv2.hconcat([a, gap.astype(a.dtype), b]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--labels", default=None, help="YOLO label file; otherwise looked up in the ndjson")
    p.add_argument("--ndjson", default=str(REPO_ROOT / "ingredients.ndjson"))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out", default=str(REPO_ROOT / "demo/results/example"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Ground truth and detections
    gt = ground_truth(args.image, args.ndjson, args.labels)
    draw_boxes(args.image, gt, out / "example_gt.jpg")
    save_annotated(args.image, out / "example_pred.jpg", conf=args.conf, weights=args.weights)
    side_by_side(out / "example_gt.jpg", out / "example_pred.jpg", out / "example.jpg")
    found = detections(args.image, conf=args.conf, weights=args.weights)
    detected = sorted({n for n, _ in found})
    true_names = sorted({b[0] for b in gt})

    # Recipe
    known = recipe_model.known_ingredients(detected)
    recipe = recipe_model.generate(known) if known else "(no known ingredients)"
    used = round(recipe_model.coverage(known, recipe) * len(known)) if known else 0

    lines = [f"Image: {Path(args.image).name}",
             f"Ground truth ({len(gt)} boxes): {', '.join(true_names)}",
             "Detections: " + ", ".join(f"{n} {s:.2f}" for n, s in sorted(found, key=lambda x: -x[1])),
             f"Detected ingredients: {', '.join(detected)}",
             f"Correct: {', '.join(sorted(set(detected) & set(true_names))) or '-'}",
             f"Missed: {', '.join(sorted(set(true_names) - set(detected))) or '-'}",
             f"Wrong: {', '.join(sorted(set(detected) - set(true_names))) or '-'}",
             "", "Recipe:", recipe, "", f"Ingredients used in the recipe: {used}/{len(known)}"]
    (out / "example.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out / 'example.jpg'} and {out / 'example.txt'}")


if __name__ == "__main__":
    main()
