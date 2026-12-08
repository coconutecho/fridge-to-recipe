# Report draft – Detection sections 

## 1. Ingredient detection with YOLO26
We detect raw ingredients with YOLO26, the latest Ultralytics single-stage detector. We start from COCO-pretrained weights and fine-tune all layers on our ingredient dataset; COCO has only a few food classes, so fine-tuning is required for our 129 classes. YOLO26 is end-to-end and NMS-free: its head uses one-to-one label assignment, so it outputs at most one box per object and needs no non-maximum suppression, which simplifies deployment and lowers latency. Baseline: yolo26n; compared with yolo26s. They have 2.6M and 10.0M parameters.

At inference, `detect(img)` keeps boxes above a confidence threshold (0.25), maps raw class names to the recipe vocabulary (merging egg/eggs and chili/chilli, dropping non-ingredients like "pot" and "-"), and returns the de-duplicated list passed to the recipe Transformer.

## 2. Training setup
| Setting | Value |
|---|---|
| Model | yolo26n.pt (COCO-pretrained) |
| Data | Ultralytics "ingredients", 129 classes; 6,352 train / 1,394 val / 1,112 test |
| Image size | 640 |
| Epochs | 20 (3 warm-up) |
| Batch | 16 |
| Optimizer | AdamW (lr 7.5e-5, lrf 0.01, momentum 0.9, wd 5e-4), chosen by Ultralytics `optimizer=auto` |
| Loss weights | box 7.5, cls 0.5, L1 box distance 1.5 (YOLO26 has no DFL) |
| Default aug | mosaic 1.0 (off last 10 epochs), HSV (0.015/0.7/0.4), translate 0.1, scale 0.5, fliplr 0.5 |
| Hardware | Colab T4, ~110 s/epoch (~37 min) |
| Reproducibility | seed 0, deterministic |

The table above is the baseline. The final model uses yolo26s, AdamW lr 0.001 and 30 epochs (39 min on a Colab L4); other settings are unchanged.

Tuning first compares AdamW lr 7.5e-5 vs 0.001, then yolo26n vs yolo26s at the better learning rate. Rotation and occlusion are each tested on yolo26n against `tune_lr001`.

| Run | Model | lr0 | Augmentation | Epochs | val mAP50 | val mAP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|
| trainingrun_1 (baseline) | n | 7.5e-5 | default | 20 | 0.477 | 0.304 | 0.654 | 0.421 |
| tune_lr001 | n | 0.001 | default | 20 | 0.622 | 0.421 | 0.636 | 0.613 |
| tune_s640 | s | 0.001 | default | 20 | 0.673 | 0.465 | 0.754 | 0.603 |
| aug_rotation | n | 0.001 | + rotation ±15° | 20 | 0.612 | 0.401 | 0.702 | 0.546 |
| aug_occlusion | n | 0.001 | + CutMix 0.5 | 20 | 0.629 | 0.423 | 0.692 | 0.579 |
| **final** | s | 0.001 | default | 30 | **0.698** | **0.489** | 0.769 | 0.637 |

All runs use image size 640 and one seed. Figure: `detection/results/experiments_map.png`.

## 3. Results
**Learning rate** gave the largest gain (+0.117 mAP50-95): the automatically chosen 7.5e-5 was too low for 20 epochs. **Model size** added +0.044. Training for 30 epochs instead of 20 added another +0.024, and validation mAP was still rising slowly at the end, so longer training might help further.

**Augmentation** did not help beyond the defaults. Rotation lowered mAP50-95 by 0.020. CutMix changed it by +0.002, below our 0.003 threshold for keeping a change, so neither was used in the final model.

| Test set | Images | Model | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|---|
| Full | 1,112 | Baseline | 0.442 | 0.284 | 0.640 | 0.413 |
| Full | 1,112 | Final | 0.659 | 0.460 | 0.765 | 0.602 |
| Leaked images removed | 950 | Baseline | 0.430 | 0.278 | 0.599 | 0.412 |
| Leaked images removed | 950 | **Final** | **0.603** | **0.414** | 0.723 | 0.555 |
| Leaked images and related fridge series removed | 864 | Baseline | 0.347 | 0.228 | 0.559 | 0.337 |
| Leaked images and related fridge series removed | 864 | Final | 0.529 | 0.367 | 0.654 | 0.490 |

**Data leakage.** While checking the results we found that the dataset's published split places altered copies of the same photo (noise, black squares, rotation) in both train and test. By matching source file names we identified 162 such test images (15% of images, 31% of boxes), mostly fridge photos. The final model scores 0.893 mAP50 on them, so the full test score is too optimistic. We treat the 950-image result as our main test score. Many remaining fridge photos show the same fridge as the training set; the 864-image rows also exclude those two photo series (`DSC_*`, `photo_*`). The final model beats the baseline by 0.14–0.18 mAP50-95 on all three sets. The subsets contain different classes (84, 78 and 72), so compare models within a set rather than scores across sets. Validation has the same problem (299 of 1,394 images), which may have influenced model selection.

**Per class** (full test set, AP50-95, at least 20 boxes). Strongest: butter 0.81, sugar 0.79, lettuce 0.79, chicken 0.78. Weakest among classes with training data: oil 0.02, raddish 0.04, egg 0.07, pea 0.10, leek 0.11. Chili (163 boxes) and bitter melon (116) score 0 because they have no training images; all training chillies are labelled "chilli".

## 4. Demo
image → `detect()` → ingredient names → `generate(ingredients)` → cooking steps. Command-line (`python demo/demo.py photo.jpg`), saves an annotated image; detection runs on a laptop CPU in well under a second. TODO: results on Y1's 10–20 real photos (found vs present, typical misses, 1–2 example outputs).

## Data issues / limitations
- Duplicate/misspelled classes (egg/eggs, bean/beans, chili/chilli, radish/raddish, apple/greenapple, yogurt/yogurt-occluded, salad/green-salad, pomegrante, mayonaise, marmelade, humus) split examples across labels; merged at inference only — merging before training would be better.
- Non-ingredient classes: "-", "pot", "dairy"; plus prepared foods/drinks (cake, candy, coffee, juice, smoothie…).
- Only 82/129 classes appear in val; 8 have 1–2 boxes (salt, tuna, sour cream, spring onion…), so their AP is noise; 11 classes have baseline AP50 = 0.
- Four classes have no training images: bitter melon, chili, pawpaw, tuna.
- Some ground-truth boxes are visibly misplaced or incomplete (e.g. egg, spinach and radish photos), which lowers both training quality and measured AP.
- Train, validation and test share altered copies of the same photos (see Results). A split grouped by source photo would fix this.
- Each configuration was trained once, so differences of a few thousandths are not meaningful.
