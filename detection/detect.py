"""Detect ingredients in an image."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from class_map import clean_name

DEFAULT_WEIGHTS = HERE / "weights" / "final_best.pt"

# Loaded model cache
_models = {}


def load_model(weights=DEFAULT_WEIGHTS):
    weights = str(weights)
    if weights not in _models:
        from ultralytics import YOLO
        _models[weights] = YOLO(weights)
    return _models[weights]


def _predict(img, conf, weights, imgsz):
    """Run the model on one image."""
    model = load_model(weights)
    return model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]


def detections(img, conf=0.25, weights=DEFAULT_WEIGHTS, imgsz=640):
    """Return (name, confidence) for each detected box."""
    result = _predict(img, conf, weights, imgsz)
    out = []
    for cls_id, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        name = clean_name(result.names[int(cls_id)])
        if name is not None and score >= conf:
            out.append((name, float(score)))
    return out


def detect(img, conf=0.25, weights=DEFAULT_WEIGHTS, imgsz=640):
    """Return the unique ingredient names in an image."""
    return sorted({name for name, _ in detections(img, conf, weights, imgsz)})


def save_annotated(img, out_path, conf=0.25, weights=DEFAULT_WEIGHTS, imgsz=640):
    """Save the image with boxes drawn."""
    import cv2
    result = _predict(img, conf, weights, imgsz)
    cv2.imwrite(str(out_path), result.plot())
    return out_path


def main():
    p = argparse.ArgumentParser(description="Detect ingredients in an image.")
    p.add_argument("image")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--save", default=None, help="path to save an annotated image")
    p.add_argument("--verbose", action="store_true", help="also print each box and its confidence")
    args = p.parse_args()

    if args.verbose:
        for name, score in sorted(detections(args.image, args.conf, args.weights, args.imgsz),
                                  key=lambda x: -x[1]):
            print(f"  {name:<16} {score:.2f}")
    names = detect(args.image, args.conf, args.weights, args.imgsz)
    print(names)
    if args.save:
        save_annotated(args.image, args.save, args.conf, args.weights, args.imgsz)
        print("saved", args.save)


if __name__ == "__main__":
    main()
