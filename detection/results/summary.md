# Detection results

## Validation

| name | model | imgsz | lr0 | aug | epochs | mAP50 | mAP50-95 | precision | recall | minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| trainingrun_1 | yolo26n.pt | 640 | 7.5e-05 | baseline | 20 | 0.4765 | 0.3039 | 0.6543 | 0.4205 | 36.8 |
| tune_lr001 | yolo26n.pt | 640 | 0.001 | baseline | 20 | 0.6223 | 0.4207 | 0.6361 | 0.6126 | 19.9 |
| tune_s640 | yolo26s.pt | 640 | 0.001 | baseline | 20 | 0.6727 | 0.4647 | 0.7543 | 0.6028 | 26.1 |
| aug_rotation | yolo26n.pt | 640 | 0.001 | rotation | 20 | 0.6122 | 0.401 | 0.7015 | 0.546 | 20.1 |
| aug_occlusion | yolo26n.pt | 640 | 0.001 | occlusion | 20 | 0.6292 | 0.4227 | 0.692 | 0.5791 | 20.0 |
| final | yolo26s.pt | 640 | 0.001 | baseline | 30 | 0.6984 | 0.4887 | 0.7689 | 0.6366 | 39.0 |

Selected model: final
Augmentations kept: none

## Test

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| baseline | 0.4416 | 0.2838 | 0.6405 | 0.4133 |
| selected | 0.6593 | 0.4602 | 0.7649 | 0.6021 |
