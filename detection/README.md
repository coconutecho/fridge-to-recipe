# Detection

Install: `pip install -r detection/requirements.txt`

| Script | Use |
|---|---|
| `prepare_data.py` | Download the dataset in YOLO format |
| `train_yolo.py` | Train one configuration |
| `run_all.py` | Run tuning, augmentation, final training and test evaluation |
| `eval_yolo.py` | Overall and per-class metrics for one model |
| `detect.py` | `detect(img)` returns ingredient names |
| `class_map.py` | Map detector classes to recipe vocabulary |
| `Y2_experiments.ipynb` | Run everything on Colab |

```bash
python detection/prepare_data.py --out /content/ingredients
python detection/run_all.py --out /content/drive/MyDrive/fridge_yolo --hours 2.25
python detection/detect.py photo.jpg --save annotated.jpg
python demo/demo.py photo.jpg
```

`detect.py` and the demo use `detection/weights/final_best.pt` by default. Results are in `detection/results/`.

```bash
# Use the baseline model instead
python demo/demo.py photo.jpg --weights runs/trainingrun_1/weights/best.pt
```

The demo uses the recipe team's `recipe/generate.py` (beam size 5 with de-duplication) when `recipe/experiments/warmup_500/best.pt` is present (stored with Git LFS).

```bash
# Recipe coverage for greedy vs beam decoding on test-set ingredient lists
python demo/eval_pipeline.py --n 100
# End-to-end example figure (ground truth vs detections, plus recipe)
python demo/example_figure.py path/to/test_image.jpg
```
