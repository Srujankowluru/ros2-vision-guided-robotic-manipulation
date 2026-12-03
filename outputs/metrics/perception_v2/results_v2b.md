# Perception benchmark v2 (SYNTHETIC; NOT Gazebo, NOT a real sensor)

Seeds [0, 1, 2, 3, 4], 40 scenes per (seed, condition, scene kind). Mask sources: gt_exact = true mask (oracle upper bound); gt = true mask with perturbed boundary; rule = depth/table rule; yolo_ft = YOLO11n-seg fine-tuned on synthetic renders (in-domain); yolo_coco = COCO-pretrained, zero-shot. All feed the same point-cloud geometry and decision stage. Error = distance to the true box centre (mm), yaw error modulo 90 deg. CI = bootstrap over scenes (the five seeds are pooled; per-seed means are in the JSON).

## condition: depth noise + photometric = ideal+std

600 scenes (0 with the target fully hidden, excluded).

### all scenes (n=600)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.6 [0.5, 0.8] | 0.5 | 0.7 | 0.3 / 0.7 | 592 | 6 | 2 | 0 of 592 (0%, CI 0%-1%) | 100% |
| gt | 0.89 | 0.94 | 99% | 100% | 2.1 [1.7, 2.6] | 0.5 | 5.1 | 0.3 / 0.8 | 576 | 20 | 4 | 2 of 576 (0%, CI 0%-1%) | 98% |
| rule | 0.76 | 0.85 | 91% | 100% | 19.0 [16.6, 21.7] | 1.0 | 99.5 | 0.3 / 26.7 | 323 | 250 | 27 | 0 of 323 (0%, CI 0%-1%) | 98% |
| yolo_ft | 0.93 | 0.96 | 99% | 98% | 0.9 [0.7, 1.4] | 0.5 | 1.5 | 0.3 / 1.0 | 583 | 8 | 9 | 0 of 583 (0%, CI 0%-1%) | 100% |
| yolo_coco | 0.60 | 0.70 | 58% | 71% | 24.8 [21.9, 28.2] | 24.8 | 108.9 | 0.4 / 28.3 | 192 | 234 | 174 | 0 of 192 (0%, CI 0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 35.6 [34.5, 36.9] | 33.1 | 23.4 |
| A_yolo_ftbox | 99% | 35.4 [34.2, 36.6] | 32.8 | 23.4 |
| B_yolo_ft | 100% | 10.0 [9.6, 10.6] | 9.6 | 0.0 |
| D_existing | 100% | 16.3 [14.5, 18.1] | 5.2 | 0.0 |

### isolated (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.5 [0.5, 0.5] | 0.5 | 0.6 | 0.2 / 0.6 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 1.3 [1.1, 1.6] | 0.5 | 4.7 | 0.3 / 0.7 | 200 | 0 | 0 | 1 of 200 (0%, CI 0%-3%) | 98% |
| rule | 0.92 | 0.96 | 100% | 100% | 0.5 [0.5, 0.5] | 0.5 | 0.6 | 0.2 / 0.6 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 0.6 [0.5, 0.6] | 0.5 | 1.0 | 0.3 / 0.7 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| yolo_coco | 0.83 | 0.88 | 94% | 78% | 0.5 [0.5, 0.5] | 0.5 | 0.6 | 0.3 / 0.6 | 156 | 0 | 44 | 0 of 156 (0%, CI 0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.2 [33.0, 33.4] | 33.3 | 23.8 |
| A_yolo_ftbox | 100% | 32.9 [32.7, 33.1] | 33.0 | 23.8 |
| B_yolo_ft | 100% | 9.9 [9.8, 10.0] | 9.8 | 0.0 |
| D_existing | 100% | 0.3 [0.2, 0.5] | 0.1 | 0.0 |

### occluded (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.9 [0.6, 1.4] | 0.5 | 1.6 | 0.3 / 0.8 | 192 | 6 | 2 | 0 of 192 (0%, CI 0%-2%) | 100% |
| gt | 0.87 | 0.92 | 98% | 100% | 3.4 [2.3, 4.9] | 0.5 | 13.4 | 0.3 / 1.9 | 177 | 19 | 4 | 0 of 177 (0%, CI 0%-2%) | 98% |
| rule | 0.70 | 0.80 | 83% | 100% | 41.2 [34.7, 47.4] | 0.8 | 119.7 | 0.5 / 38.4 | 102 | 71 | 27 | 0 of 102 (0%, CI 0%-4%) | 100% |
| yolo_ft | 0.90 | 0.93 | 98% | 96% | 1.5 [0.7, 2.8] | 0.5 | 2.3 | 0.3 / 1.0 | 184 | 8 | 8 | 0 of 184 (0%, CI -0%-2%) | 100% |
| yolo_coco | 0.53 | 0.62 | 49% | 50% | 61.0 [51.6, 71.3] | 75.5 | 135.9 | 12.3 / 38.5 | 36 | 63 | 101 | 0 of 36 (0%, CI 0%-10%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 40.8 [37.6, 44.6] | 32.9 | 22.3 |
| A_yolo_ftbox | 98% | 40.8 [37.7, 44.7] | 32.7 | 22.3 |
| B_yolo_ft | 100% | 11.8 [10.4, 13.6] | 9.5 | 0.1 |
| D_existing | 100% | 36.7 [32.5, 41.2] | 35.5 | 2.3 |

### touching (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.4 [0.4, 0.5] | 0.4 | 0.6 | 0.3 / 0.8 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 1.6 [1.4, 1.8] | 1.2 | 4.1 | 0.3 / 0.8 | 199 | 1 | 0 | 1 of 199 (1%, CI 0%-3%) | 96% |
| rule | 0.67 | 0.80 | 91% | 100% | 15.4 [14.5, 16.4] | 14.7 | 26.6 | 0.3 / 1.3 | 21 | 179 | 0 | 0 of 21 (0%, CI 0%-15%) | 62% |
| yolo_ft | 0.94 | 0.97 | 100% | 100% | 0.7 [0.6, 0.7] | 0.5 | 1.5 | 0.3 / 1.0 | 199 | 0 | 1 | 0 of 199 (0%, CI 0%-2%) | 100% |
| yolo_coco | 0.43 | 0.59 | 30% | 86% | 25.9 [25.8, 26.0] | 26.0 | 27.1 | 0.5 / 1.3 | 0 | 171 | 29 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.8 [32.5, 33.1] | 33.1 | 24.4 |
| A_yolo_ftbox | 100% | 32.5 [32.2, 32.8] | 32.8 | 24.4 |
| B_yolo_ft | 100% | 8.5 [8.1, 8.8] | 9.4 | 0.0 |
| D_existing | 100% | 11.8 [10.8, 12.8] | 10.1 | 0.1 |

### occl_none (n=384)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.5 [0.5, 0.5] | 0.5 | 0.6 | 0.2 / 0.7 | 384 | 0 | 0 | 0 of 384 (0%, CI 0%-1%) | 100% |
| gt | 0.91 | 0.95 | 100% | 100% | 1.3 [1.2, 1.5] | 0.5 | 4.0 | 0.3 / 0.7 | 384 | 0 | 0 | 1 of 384 (0%, CI 0%-1%) | 98% |
| rule | 0.86 | 0.92 | 100% | 100% | 4.5 [3.7, 5.4] | 0.5 | 17.4 | 0.3 / 0.9 | 290 | 92 | 2 | 0 of 290 (0%, CI -0%-1%) | 98% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 0.6 [0.6, 0.6] | 0.5 | 1.2 | 0.3 / 0.8 | 384 | 0 | 0 | 0 of 384 (0%, CI 0%-1%) | 100% |
| yolo_coco | 0.72 | 0.81 | 81% | 72% | 10.2 [8.3, 12.4] | 0.5 | 26.1 | 0.3 / 1.2 | 183 | 92 | 109 | 0 of 183 (0%, CI 0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.1 [33.0, 33.3] | 33.2 | 23.2 |
| A_yolo_ftbox | 100% | 32.8 [32.7, 33.0] | 32.9 | 23.2 |
| B_yolo_ft | 100% | 9.8 [9.7, 9.9] | 9.8 | 0.0 |
| D_existing | 100% | 4.9 [4.0, 5.9] | 0.1 | 0.0 |

### occl_light (n=158)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 0.5 [0.5, 0.6] | 0.5 | 0.7 | 0.3 / 0.8 | 158 | 0 | 0 | 0 of 158 (0%, CI -0%-2%) | 100% |
| gt | 0.88 | 0.93 | 100% | 100% | 2.0 [1.6, 2.5] | 1.6 | 7.3 | 0.3 / 0.8 | 153 | 5 | 0 | 1 of 153 (1%, CI 0%-4%) | 96% |
| rule | 0.63 | 0.77 | 91% | 100% | 35.8 [30.2, 41.1] | 24.6 | 109.5 | 0.4 / 33.2 | 29 | 116 | 13 | 0 of 29 (0%, CI 0%-12%) | 97% |
| yolo_ft | 0.93 | 0.96 | 100% | 100% | 0.6 [0.6, 0.7] | 0.5 | 1.1 | 0.3 / 1.0 | 158 | 0 | 0 | 0 of 158 (0%, CI -0%-2%) | 100% |
| yolo_coco | 0.45 | 0.59 | 22% | 70% | 39.5 [33.9, 46.0] | 26.8 | 111.5 | 0.6 / 31.9 | 9 | 101 | 48 | 0 of 9 (0%, CI 0%-30%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.5 [32.1, 32.8] | 32.6 | 25.1 |
| A_yolo_ftbox | 100% | 32.3 [31.9, 32.6] | 32.6 | 25.1 |
| B_yolo_ft | 100% | 8.2 [7.8, 8.6] | 8.8 | 0.1 |
| D_existing | 100% | 30.2 [26.9, 33.4] | 24.4 | 0.6 |

### occl_heavy (n=58)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.9 [0.7, 3.3] | 0.4 | 12.1 | 0.3 / 1.5 | 50 | 6 | 2 | 0 of 50 (0%, CI 0%-7%) | 100% |
| gt | 0.81 | 0.88 | 91% | 98% | 7.6 [3.7, 12.3] | 0.6 | 59.1 | 0.4 / 13.7 | 39 | 15 | 4 | 0 of 39 (0%, CI 0%-9%) | 95% |
| rule | 0.46 | 0.60 | 34% | 100% | 69.7 [58.2, 81.1] | 80.8 | 127.7 | 4.9 / 39.2 | 4 | 42 | 12 | 0 of 4 (0%, CI 0%-49%) | 100% |
| yolo_ft | 0.78 | 0.84 | 91% | 84% | 4.3 [1.3, 9.1] | 0.7 | 18.6 | 0.5 / 10.2 | 41 | 8 | 9 | 0 of 41 (0%, CI 0%-9%) | 100% |
| yolo_coco | 0.17 | 0.26 | 2% | 71% | 83.0 [71.0, 94.3] | 86.1 | 142.3 | 16.1 / 41.6 | 0 | 41 | 17 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 60.7 [50.7, 71.8] | 35.2 | 20.1 |
| A_yolo_ftbox | 91% | 63.0 [52.3, 74.5] | 35.6 | 19.7 |
| B_yolo_ft | 100% | 17.2 [11.6, 22.8] | 10.9 | 2.7 |
| D_existing | 98% | 54.1 [45.1, 62.9] | 57.4 | 8.5 |

### by target occlusion (visible pixel fraction: none >= 95%, light >= 60%, heavy < 60%)

| bucket | n | source | 3D err median mm | 3D err mean mm | accept | accepted with xy err > 10 mm |
|---|---|---|---|---|---|---|
| none | 384 | gt_exact | 0.5 | 0.5 | 100% | 0 of 384 |
| none | 384 | gt | 0.5 | 1.3 | 100% | 1 of 384 |
| none | 384 | rule | 0.5 | 4.5 | 76% | 0 of 290 |
| none | 384 | yolo_ft | 0.5 | 0.6 | 100% | 0 of 384 |
| none | 384 | yolo_coco | 0.5 | 10.2 | 48% | 0 of 183 |
| light | 158 | gt_exact | 0.5 | 0.5 | 100% | 0 of 158 |
| light | 158 | gt | 1.6 | 2.0 | 97% | 1 of 153 |
| light | 158 | rule | 24.6 | 35.8 | 18% | 0 of 29 |
| light | 158 | yolo_ft | 0.5 | 0.6 | 100% | 0 of 158 |
| light | 158 | yolo_coco | 26.8 | 39.5 | 6% | 0 of 9 |
| heavy | 58 | gt_exact | 0.4 | 1.9 | 86% | 0 of 50 |
| heavy | 58 | gt | 0.6 | 7.6 | 67% | 0 of 39 |
| heavy | 58 | rule | 80.8 | 69.7 | 7% | 0 of 4 |
| heavy | 58 | yolo_ft | 0.7 | 4.3 | 71% | 0 of 41 |
| heavy | 58 | yolo_coco | 86.1 | 83.0 | 0% | 0 of 0 |

### uncertainty vs actual error (method C, all scenes of this condition)

| source | poses with sigma | median sigma mm | Spearman(err, sigma) | err within 2 sigma | low-sigma half: <= 5 mm / <= 10 mm | high-sigma half: <= 5 mm / <= 10 mm |
|---|---|---|---|---|---|---|
| gt_exact | 600 | 0.5 | 0.11 | 98% | 100% / 100% | 99% / 99% |
| gt | 599 | 0.5 | 0.34 | 61% | 99% / 99% | 91% / 96% |
| rule | 600 | 0.5 | -0.07 | 50% | 38% / 46% | 68% / 71% |
| yolo_ft | 591 | 0.5 | 0.15 | 90% | 100% / 100% | 98% / 99% |
| yolo_coco | 427 | 0.5 | -0.45 | 45% | 12% / 12% | 78% / 78% |

### per-seed mean 3D error (mm) of posed scenes

| source | seeds | mean over seeds | std over seeds |
|---|---|---|---|
| gt_exact | 0.6, 0.6, 0.7, 0.7, 0.5 | 0.6 | 0.1 |
| gt | 1.8, 3.3, 1.8, 1.8, 1.9 | 2.1 | 0.7 |
| rule | 18.0, 19.8, 20.9, 14.9, 21.6 | 19.0 | 2.7 |
| yolo_ft | 0.6, 0.8, 1.7, 0.8, 0.6 | 0.9 | 0.4 |
| yolo_coco | 19.1, 30.0, 31.5, 15.9, 26.3 | 24.6 | 6.8 |

## condition: depth noise + photometric = moderate+std

600 scenes (1 with the target fully hidden, excluded).

### all scenes (n=599)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.6 [1.5, 1.8] | 1.4 | 2.3 | 0.8 / 3.4 | 586 | 5 | 8 | 0 of 586 (0%, CI 0%-1%) | 99% |
| gt | 0.88 | 0.93 | 98% | 99% | 2.6 [2.3, 3.1] | 1.8 | 4.8 | 0.8 / 3.7 | 580 | 8 | 11 | 2 of 580 (0%, CI 0%-1%) | 97% |
| rule | 0.73 | 0.83 | 89% | 100% | 22.0 [19.5, 24.8] | 4.9 | 99.5 | 1.3 / 36.1 | 341 | 203 | 55 | 4 of 341 (1%, CI 0%-3%) | 87% |
| yolo_ft | 0.93 | 0.96 | 99% | 98% | 1.8 [1.6, 2.2] | 1.5 | 2.4 | 1.0 / 4.6 | 582 | 2 | 15 | 0 of 582 (0%, CI 0%-1%) | 99% |
| yolo_coco | 0.60 | 0.71 | 58% | 72% | 27.6 [24.3, 30.9] | 24.2 | 116.1 | 0.7 / 30.6 | 188 | 245 | 166 | 0 of 188 (0%, CI 0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 34.5 [33.6, 35.6] | 32.8 | 24.2 |
| A_yolo_ftbox | 99% | 34.2 [33.3, 35.4] | 32.6 | 24.3 |
| B_yolo_ft | 100% | 10.5 [10.1, 11.1] | 10.3 | 1.1 |
| D_existing | 99% | 19.4 [17.6, 21.3] | 7.8 | 1.5 |

### isolated (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.5 [1.5, 1.6] | 1.5 | 2.1 | 0.7 / 2.3 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 2.2 [2.1, 2.4] | 1.7 | 4.2 | 0.7 / 2.5 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 98% |
| rule | 0.88 | 0.94 | 100% | 100% | 1.5 [1.5, 1.6] | 1.5 | 2.1 | 0.7 / 2.2 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 1.6 [1.5, 1.7] | 1.6 | 2.2 | 0.8 / 2.5 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| yolo_coco | 0.86 | 0.91 | 97% | 80% | 1.6 [1.5, 1.6] | 1.5 | 2.1 | 0.7 / 2.8 | 160 | 0 | 40 | 0 of 160 (0%, CI -0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.1 [32.8, 33.4] | 33.1 | 24.8 |
| A_yolo_ftbox | 100% | 32.9 [32.7, 33.1] | 32.9 | 24.8 |
| B_yolo_ft | 100% | 10.5 [10.4, 10.7] | 10.5 | 0.8 |
| D_existing | 100% | 4.8 [4.4, 5.1] | 3.6 | 0.9 |

### occluded (n=199)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 99% | 2.1 [1.7, 2.6] | 1.4 | 5.5 | 0.9 / 4.1 | 186 | 5 | 8 | 0 of 186 (0%, CI 0%-2%) | 98% |
| gt | 0.85 | 0.91 | 95% | 96% | 3.6 [2.6, 4.9] | 1.7 | 9.8 | 0.9 / 9.1 | 180 | 8 | 11 | 2 of 180 (1%, CI 0%-4%) | 94% |
| rule | 0.65 | 0.77 | 79% | 100% | 50.5 [43.6, 56.6] | 63.1 | 118.0 | 5.3 / 40.9 | 82 | 65 | 52 | 0 of 82 (0%, CI 0%-4%) | 99% |
| yolo_ft | 0.89 | 0.93 | 97% | 94% | 2.3 [1.7, 3.3] | 1.5 | 3.4 | 1.0 / 7.8 | 183 | 1 | 15 | 0 of 183 (0%, CI 0%-2%) | 98% |
| yolo_coco | 0.51 | 0.60 | 45% | 50% | 72.4 [62.3, 82.0] | 88.1 | 146.2 | 14.5 / 42.2 | 28 | 71 | 100 | 0 of 28 (0%, CI 0%-12%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 37.8 [35.3, 40.8] | 32.4 | 23.2 |
| A_yolo_ftbox | 97% | 37.7 [34.9, 40.8] | 32.2 | 23.2 |
| B_yolo_ft | 100% | 11.7 [10.4, 13.4] | 10.1 | 2.5 |
| D_existing | 98% | 43.2 [39.0, 47.2] | 40.2 | 6.0 |

### touching (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.3 [1.2, 1.4] | 1.3 | 2.0 | 0.9 / 3.6 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.89 | 0.94 | 100% | 100% | 2.2 [2.0, 2.4] | 2.0 | 4.1 | 0.9 / 3.6 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 98% |
| rule | 0.65 | 0.79 | 89% | 100% | 14.0 [13.0, 15.1] | 12.5 | 26.8 | 2.3 / 38.4 | 59 | 138 | 3 | 4 of 59 (7%, CI 3%-16%) | 29% |
| yolo_ft | 0.94 | 0.97 | 100% | 100% | 1.5 [1.3, 1.7] | 1.4 | 2.2 | 1.3 / 4.8 | 199 | 1 | 0 | 0 of 199 (0%, CI 0%-2%) | 100% |
| yolo_coco | 0.45 | 0.61 | 32% | 87% | 25.8 [25.6, 26.0] | 25.9 | 27.8 | 0.5 / 1.4 | 0 | 174 | 26 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.7 [32.3, 33.0] | 32.6 | 24.3 |
| A_yolo_ftbox | 100% | 32.3 [32.0, 32.6] | 32.5 | 24.3 |
| B_yolo_ft | 100% | 9.4 [9.0, 9.6] | 10.0 | 1.0 |
| D_existing | 100% | 10.9 [10.0, 11.8] | 8.8 | 1.2 |

### occl_none (n=373)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.5 [1.5, 1.5] | 1.5 | 2.1 | 0.7 / 2.7 | 373 | 0 | 0 | 0 of 373 (0%, CI -0%-1%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 2.2 [2.1, 2.4] | 1.8 | 4.3 | 0.8 / 2.6 | 371 | 2 | 0 | 0 of 371 (0%, CI 0%-1%) | 98% |
| rule | 0.83 | 0.91 | 100% | 100% | 4.6 [3.8, 5.5] | 1.7 | 13.9 | 0.9 / 31.6 | 306 | 64 | 3 | 4 of 306 (1%, CI 1%-3%) | 90% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 1.6 [1.5, 1.7] | 1.5 | 2.2 | 0.9 / 2.9 | 372 | 1 | 0 | 0 of 372 (0%, CI 0%-1%) | 100% |
| yolo_coco | 0.74 | 0.82 | 83% | 76% | 10.0 [8.6, 11.5] | 1.8 | 25.9 | 0.6 / 2.3 | 187 | 97 | 89 | 0 of 187 (0%, CI 0%-2%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.1 [32.9, 33.3] | 33.0 | 24.8 |
| A_yolo_ftbox | 100% | 32.7 [32.6, 32.9] | 32.8 | 24.8 |
| B_yolo_ft | 100% | 10.5 [10.4, 10.6] | 10.5 | 0.8 |
| D_existing | 100% | 7.7 [6.7, 8.7] | 4.4 | 1.0 |

### occl_light (n=169)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.3 [1.3, 1.4] | 1.3 | 2.2 | 0.9 / 3.2 | 169 | 0 | 0 | 0 of 169 (0%, CI 0%-2%) | 100% |
| gt | 0.88 | 0.93 | 100% | 100% | 2.2 [2.0, 2.5] | 1.9 | 4.7 | 0.9 / 3.5 | 168 | 1 | 0 | 0 of 168 (0%, CI 0%-2%) | 96% |
| rule | 0.60 | 0.75 | 85% | 100% | 41.4 [36.2, 46.9] | 25.7 | 103.8 | 2.9 / 36.0 | 31 | 106 | 32 | 0 of 31 (0%, CI -0%-11%) | 68% |
| yolo_ft | 0.93 | 0.96 | 100% | 100% | 1.5 [1.4, 1.7] | 1.5 | 2.5 | 1.1 / 4.9 | 169 | 0 | 0 | 0 of 169 (0%, CI 0%-2%) | 99% |
| yolo_coco | 0.45 | 0.59 | 21% | 66% | 53.0 [45.8, 61.2] | 27.5 | 136.3 | 0.9 / 34.5 | 1 | 111 | 57 | 0 of 1 (0%, CI 0%-79%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.7 [31.8, 33.8] | 32.4 | 24.6 |
| A_yolo_ftbox | 100% | 32.3 [31.6, 33.2] | 32.0 | 24.6 |
| B_yolo_ft | 100% | 8.9 [8.5, 9.3] | 9.4 | 1.7 |
| D_existing | 100% | 33.7 [30.2, 37.4] | 25.0 | 2.9 |

### occl_heavy (n=57)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 98% | 3.6 [2.3, 5.1] | 1.3 | 14.2 | 1.6 / 34.1 | 44 | 5 | 8 | 0 of 44 (0%, CI 0%-8%) | 93% |
| gt | 0.73 | 0.82 | 82% | 88% | 7.1 [3.5, 11.7] | 2.2 | 26.0 | 1.6 / 30.8 | 41 | 5 | 11 | 2 of 41 (5%, CI 1%-16%) | 93% |
| rule | 0.44 | 0.59 | 32% | 100% | 77.7 [68.3, 87.6] | 88.4 | 126.7 | 15.5 / 41.7 | 4 | 33 | 20 | 0 of 4 (0%, CI 0%-49%) | 75% |
| yolo_ft | 0.76 | 0.82 | 89% | 79% | 4.1 [1.6, 8.3] | 1.3 | 8.7 | 2.0 / 35.8 | 41 | 1 | 15 | 0 of 41 (0%, CI 0%-9%) | 95% |
| yolo_coco | 0.18 | 0.27 | 4% | 65% | 86.5 [74.9, 97.7] | 91.7 | 134.0 | 22.3 / 44.0 | 0 | 37 | 20 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 49.3 [40.9, 59.4] | 31.8 | 18.2 |
| A_yolo_ftbox | 89% | 51.8 [42.5, 62.8] | 32.4 | 18.2 |
| B_yolo_ft | 100% | 16.3 [11.2, 22.5] | 9.2 | 7.1 |
| D_existing | 93% | 56.4 [48.0, 64.7] | 62.0 | 12.0 |

### by target occlusion (visible pixel fraction: none >= 95%, light >= 60%, heavy < 60%)

| bucket | n | source | 3D err median mm | 3D err mean mm | accept | accepted with xy err > 10 mm |
|---|---|---|---|---|---|---|
| none | 373 | gt_exact | 1.5 | 1.5 | 100% | 0 of 373 |
| none | 373 | gt | 1.8 | 2.2 | 99% | 0 of 371 |
| none | 373 | rule | 1.7 | 4.6 | 82% | 4 of 306 |
| none | 373 | yolo_ft | 1.5 | 1.6 | 100% | 0 of 372 |
| none | 373 | yolo_coco | 1.8 | 10.0 | 50% | 0 of 187 |
| light | 169 | gt_exact | 1.3 | 1.3 | 100% | 0 of 169 |
| light | 169 | gt | 1.9 | 2.2 | 99% | 0 of 168 |
| light | 169 | rule | 25.7 | 41.4 | 18% | 0 of 31 |
| light | 169 | yolo_ft | 1.5 | 1.5 | 100% | 0 of 169 |
| light | 169 | yolo_coco | 27.5 | 53.0 | 1% | 0 of 1 |
| heavy | 57 | gt_exact | 1.3 | 3.6 | 77% | 0 of 44 |
| heavy | 57 | gt | 2.2 | 7.1 | 72% | 2 of 41 |
| heavy | 57 | rule | 88.4 | 77.7 | 7% | 0 of 4 |
| heavy | 57 | yolo_ft | 1.3 | 4.1 | 72% | 0 of 41 |
| heavy | 57 | yolo_coco | 91.7 | 86.5 | 0% | 0 of 0 |

### uncertainty vs actual error (method C, all scenes of this condition)

| source | poses with sigma | median sigma mm | Spearman(err, sigma) | err within 2 sigma | low-sigma half: <= 5 mm / <= 10 mm | high-sigma half: <= 5 mm / <= 10 mm |
|---|---|---|---|---|---|---|
| gt_exact | 598 | 2.4 | 0.31 | 99% | 99% / 100% | 97% / 98% |
| gt | 592 | 2.4 | 0.20 | 96% | 97% / 100% | 93% / 97% |
| rule | 599 | 2.4 | 0.17 | 50% | 48% / 61% | 53% / 60% |
| yolo_ft | 587 | 2.4 | 0.25 | 99% | 99% / 100% | 98% / 99% |
| yolo_coco | 434 | 2.4 | -0.39 | 43% | 27% / 27% | 60% / 60% |

### per-seed mean 3D error (mm) of posed scenes

| source | seeds | mean over seeds | std over seeds |
|---|---|---|---|
| gt_exact | 1.6, 1.8, 1.5, 1.8, 1.5 | 1.6 | 0.2 |
| gt | 2.9, 3.3, 2.3, 2.3, 2.4 | 2.6 | 0.4 |
| rule | 23.2, 25.7, 23.5, 22.1, 15.4 | 22.0 | 3.9 |
| yolo_ft | 1.7, 1.6, 1.5, 1.8, 2.2 | 1.8 | 0.3 |
| yolo_coco | 26.0, 30.7, 32.6, 26.5, 21.9 | 27.6 | 4.2 |

## condition: depth noise + photometric = heavy+std

600 scenes (2 with the target fully hidden, excluded).

### all scenes (n=598)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 3.8 [3.7, 4.0] | 3.7 | 5.7 | 1.7 / 7.2 | 579 | 1 | 18 | 1 of 579 (0%, CI 0%-1%) | 90% |
| gt | 0.89 | 0.94 | 100% | 100% | 4.3 [4.2, 4.5] | 4.1 | 6.8 | 1.6 / 6.9 | 563 | 3 | 32 | 3 of 563 (1%, CI 0%-2%) | 77% |
| rule | 0.67 | 0.79 | 86% | 100% | 20.6 [18.1, 23.3] | 5.4 | 100.8 | 2.8 / 38.1 | 395 | 112 | 91 | 21 of 395 (5%, CI 4%-8%) | 69% |
| yolo_ft | 0.93 | 0.96 | 99% | 99% | 4.2 [3.9, 4.5] | 3.8 | 6.0 | 1.9 / 8.7 | 573 | 4 | 21 | 2 of 573 (0%, CI 0%-1%) | 87% |
| yolo_coco | 0.61 | 0.71 | 60% | 71% | 27.5 [24.3, 30.9] | 22.1 | 115.6 | 1.4 / 26.2 | 181 | 233 | 184 | 0 of 181 (0%, CI 0%-2%) | 85% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 34.5 [33.7, 35.4] | 33.1 | 22.4 |
| A_yolo_ftbox | 100% | 34.8 [33.8, 36.1] | 32.7 | 22.4 |
| B_yolo_ft | 100% | 13.0 [12.7, 13.4] | 12.7 | 2.7 |
| D_existing | 100% | 20.5 [18.8, 22.3] | 10.5 | 20.6 |

### isolated (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 4.0 [3.8, 4.1] | 3.9 | 5.6 | 1.4 / 4.7 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 86% |
| gt | 0.90 | 0.95 | 100% | 100% | 4.5 [4.3, 4.6] | 4.4 | 6.5 | 1.3 / 4.4 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 70% |
| rule | 0.78 | 0.88 | 100% | 100% | 4.0 [3.8, 4.1] | 3.9 | 5.6 | 1.3 / 4.7 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 86% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 4.0 [3.9, 4.2] | 4.0 | 5.6 | 1.5 / 4.7 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 84% |
| yolo_coco | 0.84 | 0.90 | 96% | 78% | 4.0 [3.8, 4.1] | 3.8 | 5.6 | 1.6 / 4.9 | 155 | 0 | 45 | 0 of 155 (0%, CI 0%-2%) | 85% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.2 [32.8, 33.6] | 33.3 | 20.2 |
| A_yolo_ftbox | 100% | 32.7 [32.3, 33.0] | 32.4 | 20.2 |
| B_yolo_ft | 100% | 13.1 [13.0, 13.2] | 13.0 | 1.7 |
| D_existing | 100% | 9.5 [9.2, 9.7] | 9.2 | 19.7 |

### occluded (n=198)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 99% | 4.1 [3.8, 4.5] | 3.7 | 8.6 | 1.9 / 13.3 | 183 | 1 | 14 | 1 of 183 (1%, CI 0%-3%) | 89% |
| gt | 0.87 | 0.93 | 99% | 99% | 4.8 [4.4, 5.2] | 4.1 | 10.2 | 1.7 / 17.7 | 173 | 3 | 22 | 3 of 173 (2%, CI 1%-5%) | 77% |
| rule | 0.62 | 0.75 | 76% | 99% | 45.2 [38.8, 51.2] | 24.3 | 119.2 | 3.8 / 38.6 | 95 | 47 | 56 | 1 of 95 (1%, CI 0%-6%) | 84% |
| yolo_ft | 0.91 | 0.95 | 98% | 98% | 4.8 [4.0, 6.0] | 3.9 | 8.2 | 2.2 / 24.7 | 181 | 2 | 15 | 2 of 181 (1%, CI 0%-4%) | 85% |
| yolo_coco | 0.55 | 0.64 | 52% | 46% | 70.6 [59.5, 81.3] | 87.6 | 144.0 | 12.7 / 42.1 | 26 | 58 | 114 | 0 of 26 (0%, CI 0%-13%) | 88% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 37.1 [34.8, 40.3] | 32.7 | 22.1 |
| A_yolo_ftbox | 99% | 39.1 [36.1, 42.5] | 32.6 | 22.1 |
| B_yolo_ft | 100% | 13.5 [12.7, 14.8] | 12.6 | 5.7 |
| D_existing | 99% | 40.9 [36.8, 45.3] | 31.4 | 20.4 |

### touching (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 3.4 [3.3, 3.5] | 3.4 | 5.0 | 1.9 / 6.7 | 196 | 0 | 4 | 0 of 196 (0%, CI 0%-2%) | 95% |
| gt | 0.90 | 0.94 | 100% | 100% | 3.8 [3.7, 4.0] | 3.8 | 5.9 | 1.9 / 5.8 | 190 | 0 | 10 | 0 of 190 (0%, CI 0%-2%) | 83% |
| rule | 0.61 | 0.75 | 83% | 100% | 13.1 [12.0, 14.3] | 9.7 | 28.5 | 8.0 / 42.1 | 100 | 65 | 35 | 20 of 100 (20%, CI 13%-29%) | 19% |
| yolo_ft | 0.94 | 0.97 | 100% | 100% | 3.7 [3.4, 4.0] | 3.4 | 5.2 | 2.5 / 8.4 | 192 | 2 | 6 | 0 of 192 (0%, CI 0%-2%) | 94% |
| yolo_coco | 0.44 | 0.60 | 32% | 88% | 25.7 [25.2, 26.1] | 25.7 | 30.0 | 0.7 / 3.1 | 0 | 175 | 25 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.1 [32.7, 33.5] | 33.2 | 24.4 |
| A_yolo_ftbox | 100% | 32.7 [32.4, 33.1] | 32.9 | 24.4 |
| B_yolo_ft | 100% | 12.4 [12.2, 12.6] | 12.5 | 2.1 |
| D_existing | 100% | 11.2 [10.6, 11.9] | 9.6 | 22.5 |

### occl_none (n=402)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 3.9 [3.8, 3.9] | 3.8 | 5.4 | 1.5 / 5.0 | 401 | 0 | 1 | 0 of 401 (0%, CI -0%-1%) | 89% |
| gt | 0.91 | 0.95 | 100% | 100% | 4.3 [4.1, 4.4] | 4.2 | 6.4 | 1.5 / 4.9 | 401 | 0 | 1 | 1 of 401 (0%, CI 0%-1%) | 76% |
| rule | 0.74 | 0.85 | 100% | 100% | 6.4 [5.5, 7.3] | 4.4 | 12.3 | 2.0 / 37.7 | 350 | 27 | 25 | 8 of 350 (2%, CI 1%-4%) | 73% |
| yolo_ft | 0.95 | 0.97 | 100% | 100% | 4.0 [3.9, 4.1] | 3.8 | 5.6 | 1.7 / 5.7 | 399 | 2 | 1 | 0 of 399 (0%, CI -0%-1%) | 88% |
| yolo_coco | 0.72 | 0.80 | 80% | 73% | 13.5 [11.2, 15.7] | 4.7 | 26.3 | 1.3 / 5.1 | 178 | 108 | 116 | 0 of 178 (0%, CI 0%-2%) | 85% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.2 [32.9, 33.4] | 33.2 | 21.6 |
| A_yolo_ftbox | 100% | 32.7 [32.5, 32.9] | 32.5 | 21.6 |
| B_yolo_ft | 100% | 13.0 [12.9, 13.1] | 12.9 | 2.1 |
| D_existing | 100% | 11.4 [10.6, 12.3] | 9.4 | 20.1 |

### occl_light (n=157)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 3.6 [3.3, 3.8] | 3.4 | 5.4 | 2.2 / 10.1 | 152 | 0 | 5 | 0 of 152 (0%, CI 0%-2%) | 91% |
| gt | 0.88 | 0.93 | 100% | 100% | 4.4 [4.1, 4.8] | 3.9 | 8.1 | 1.7 / 12.3 | 140 | 2 | 15 | 2 of 140 (1%, CI 0%-5%) | 79% |
| rule | 0.55 | 0.71 | 69% | 99% | 41.3 [35.8, 47.3] | 26.7 | 109.2 | 7.7 / 38.0 | 41 | 65 | 51 | 13 of 41 (32%, CI 20%-47%) | 29% |
| yolo_ft | 0.93 | 0.96 | 100% | 100% | 3.7 [3.5, 4.0] | 3.6 | 6.1 | 2.6 / 14.5 | 148 | 0 | 9 | 1 of 148 (1%, CI 0%-4%) | 89% |
| yolo_coco | 0.45 | 0.59 | 22% | 66% | 50.7 [43.1, 58.7] | 29.2 | 135.0 | 1.2 / 34.6 | 3 | 98 | 56 | 0 of 3 (0%, CI 0%-56%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.5 [31.9, 33.0] | 32.7 | 24.2 |
| A_yolo_ftbox | 100% | 32.4 [32.0, 32.9] | 32.7 | 24.2 |
| B_yolo_ft | 100% | 12.0 [11.7, 12.2] | 12.0 | 3.4 |
| D_existing | 100% | 32.6 [28.4, 36.5] | 21.5 | 22.9 |

### occl_heavy (n=39)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 97% | 5.0 [3.6, 6.7] | 2.7 | 15.2 | 3.4 / 17.9 | 26 | 1 | 12 | 1 of 26 (4%, CI 1%-19%) | 92% |
| gt | 0.78 | 0.87 | 95% | 97% | 5.1 [3.9, 6.7] | 3.5 | 15.3 | 3.8 / 24.0 | 22 | 1 | 16 | 0 of 22 (0%, CI 0%-15%) | 86% |
| rule | 0.38 | 0.54 | 13% | 100% | 85.0 [72.2, 96.5] | 96.1 | 134.0 | 22.7 / 38.1 | 4 | 20 | 15 | 0 of 4 (0%, CI 0%-49%) | 75% |
| yolo_ft | 0.80 | 0.86 | 92% | 92% | 7.9 [4.1, 14.2] | 3.0 | 16.2 | 3.8 / 31.9 | 26 | 2 | 11 | 1 of 26 (4%, CI 1%-19%) | 73% |
| yolo_coco | 0.20 | 0.30 | 5% | 69% | 90.3 [76.4, 103.5] | 98.9 | 138.8 | 19.7 / 42.3 | 0 | 27 | 12 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 55.4 [44.3, 66.3] | 34.5 | 24.7 |
| A_yolo_ftbox | 95% | 68.0 [55.2, 80.4] | 36.4 | 24.7 |
| B_yolo_ft | 100% | 17.7 [13.4, 24.6] | 12.8 | 12.8 |
| D_existing | 97% | 66.1 [57.3, 74.9] | 73.4 | 24.6 |

### by target occlusion (visible pixel fraction: none >= 95%, light >= 60%, heavy < 60%)

| bucket | n | source | 3D err median mm | 3D err mean mm | accept | accepted with xy err > 10 mm |
|---|---|---|---|---|---|---|
| none | 402 | gt_exact | 3.8 | 3.9 | 100% | 0 of 401 |
| none | 402 | gt | 4.2 | 4.3 | 100% | 1 of 401 |
| none | 402 | rule | 4.4 | 6.4 | 87% | 8 of 350 |
| none | 402 | yolo_ft | 3.8 | 4.0 | 99% | 0 of 399 |
| none | 402 | yolo_coco | 4.7 | 13.5 | 44% | 0 of 178 |
| light | 157 | gt_exact | 3.4 | 3.6 | 97% | 0 of 152 |
| light | 157 | gt | 3.9 | 4.4 | 89% | 2 of 140 |
| light | 157 | rule | 26.7 | 41.3 | 26% | 13 of 41 |
| light | 157 | yolo_ft | 3.6 | 3.7 | 94% | 1 of 148 |
| light | 157 | yolo_coco | 29.2 | 50.7 | 2% | 0 of 3 |
| heavy | 39 | gt_exact | 2.7 | 5.0 | 67% | 1 of 26 |
| heavy | 39 | gt | 3.5 | 5.1 | 56% | 0 of 22 |
| heavy | 39 | rule | 96.1 | 85.0 | 10% | 0 of 4 |
| heavy | 39 | yolo_ft | 3.0 | 7.9 | 67% | 1 of 26 |
| heavy | 39 | yolo_coco | 98.9 | 90.3 | 0% | 0 of 0 |

### uncertainty vs actual error (method C, all scenes of this condition)

| source | poses with sigma | median sigma mm | Spearman(err, sigma) | err within 2 sigma | low-sigma half: <= 5 mm / <= 10 mm | high-sigma half: <= 5 mm / <= 10 mm |
|---|---|---|---|---|---|---|
| gt_exact | 597 | 5.1 | 0.40 | 100% | 94% / 100% | 84% / 98% |
| gt | 597 | 5.1 | 0.34 | 99% | 85% / 100% | 67% / 96% |
| rule | 597 | 5.1 | 0.17 | 67% | 50% / 72% | 42% / 61% |
| yolo_ft | 595 | 5.1 | 0.35 | 99% | 91% / 99% | 82% / 98% |
| yolo_coco | 422 | 5.0 | -0.36 | 44% | 27% / 30% | 48% / 59% |

### per-seed mean 3D error (mm) of posed scenes

| source | seeds | mean over seeds | std over seeds |
|---|---|---|---|
| gt_exact | 4.0, 3.7, 3.9, 3.7, 3.8 | 3.8 | 0.1 |
| gt | 4.5, 4.4, 4.3, 4.2, 4.4 | 4.3 | 0.1 |
| rule | 21.3, 25.4, 18.7, 19.0, 18.8 | 20.7 | 2.9 |
| yolo_ft | 4.9, 4.0, 3.8, 3.9, 4.1 | 4.2 | 0.4 |
| yolo_coco | 25.2, 29.8, 27.7, 27.5, 27.2 | 27.5 | 1.6 |

## condition: depth noise + photometric = moderate+shift

600 scenes (0 with the target fully hidden, excluded).

### all scenes (n=600)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.7 [1.5, 1.9] | 1.4 | 2.2 | 0.8 / 2.9 | 590 | 2 | 8 | 1 of 590 (0%, CI 0%-1%) | 99% |
| gt | 0.90 | 0.94 | 100% | 100% | 2.6 [2.3, 2.9] | 1.8 | 5.1 | 0.8 / 3.4 | 582 | 9 | 9 | 0 of 582 (0%, CI 0%-1%) | 97% |
| rule | 0.74 | 0.84 | 90% | 100% | 20.3 [17.8, 22.8] | 4.2 | 102.5 | 1.4 / 36.0 | 352 | 202 | 46 | 4 of 352 (1%, CI 0%-3%) | 87% |
| yolo_ft | 0.87 | 0.91 | 95% | 93% | 1.9 [1.7, 2.2] | 1.5 | 2.9 | 0.9 / 3.8 | 548 | 6 | 46 | 0 of 548 (0%, CI 0%-1%) | 99% |
| yolo_coco | 0.44 | 0.53 | 46% | 33% | 22.1 [18.0, 26.8] | 24.0 | 94.7 | 0.6 / 13.6 | 85 | 114 | 401 | 0 of 85 (0%, CI 0%-4%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 35.0 [34.0, 36.2] | 32.9 | 24.2 |
| A_yolo_ftbox | 96% | 34.6 [33.6, 35.9] | 32.7 | 24.2 |
| B_yolo_ft | 100% | 10.6 [10.3, 11.0] | 10.3 | 1.0 |
| D_existing | 100% | 18.7 [16.8, 20.6] | 8.1 | 1.4 |

### isolated (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.5 [1.5, 1.6] | 1.5 | 2.1 | 0.6 / 2.3 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 2.2 [2.1, 2.3] | 1.8 | 3.9 | 0.6 / 2.4 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 98% |
| rule | 0.88 | 0.94 | 100% | 100% | 1.5 [1.5, 1.6] | 1.5 | 2.1 | 0.6 / 2.2 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| yolo_ft | 0.91 | 0.94 | 98% | 94% | 1.6 [1.6, 1.7] | 1.6 | 2.3 | 0.7 / 2.7 | 189 | 0 | 11 | 0 of 189 (0%, CI 0%-2%) | 100% |
| yolo_coco | 0.61 | 0.67 | 74% | 36% | 1.5 [1.4, 1.6] | 1.4 | 2.3 | 0.7 / 2.8 | 73 | 0 | 127 | 0 of 73 (0%, CI -0%-5%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.0 [32.8, 33.3] | 33.0 | 24.8 |
| A_yolo_ftbox | 98% | 32.7 [32.5, 33.0] | 32.9 | 24.3 |
| B_yolo_ft | 100% | 10.6 [10.5, 10.7] | 10.6 | 0.8 |
| D_existing | 100% | 5.3 [4.9, 5.8] | 3.7 | 1.1 |

### occluded (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 2.1 [1.7, 2.7] | 1.5 | 3.9 | 0.7 / 4.9 | 190 | 2 | 8 | 1 of 190 (1%, CI 0%-3%) | 98% |
| gt | 0.89 | 0.94 | 99% | 100% | 3.5 [2.7, 4.3] | 1.7 | 12.7 | 0.8 / 7.1 | 183 | 8 | 9 | 0 of 183 (0%, CI 0%-2%) | 95% |
| rule | 0.68 | 0.79 | 82% | 100% | 45.4 [39.1, 51.6] | 25.6 | 119.2 | 2.9 / 39.7 | 92 | 63 | 45 | 0 of 92 (0%, CI -0%-4%) | 99% |
| yolo_ft | 0.83 | 0.87 | 92% | 88% | 2.2 [1.7, 2.9] | 1.5 | 4.9 | 0.8 / 4.6 | 170 | 2 | 28 | 0 of 170 (0%, CI 0%-2%) | 98% |
| yolo_coco | 0.35 | 0.42 | 34% | 14% | 62.6 [42.1, 84.0] | 55.8 | 150.5 | 6.2 / 41.4 | 11 | 17 | 172 | 0 of 11 (0%, CI 0%-26%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 39.2 [36.0, 42.5] | 32.6 | 24.4 |
| A_yolo_ftbox | 93% | 38.9 [35.3, 42.3] | 32.2 | 24.6 |
| B_yolo_ft | 100% | 11.5 [10.5, 12.8] | 10.1 | 1.7 |
| D_existing | 100% | 39.3 [35.1, 43.8] | 32.8 | 4.6 |

### touching (n=200)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.3 [1.3, 1.4] | 1.3 | 2.0 | 0.9 / 3.0 | 200 | 0 | 0 | 0 of 200 (0%, CI 0%-2%) | 100% |
| gt | 0.90 | 0.94 | 100% | 100% | 2.1 [2.0, 2.3] | 1.8 | 4.1 | 0.9 / 3.3 | 199 | 1 | 0 | 0 of 199 (0%, CI 0%-2%) | 98% |
| rule | 0.66 | 0.79 | 90% | 100% | 13.9 [12.9, 15.0] | 11.3 | 26.9 | 2.4 / 36.8 | 60 | 139 | 1 | 4 of 60 (7%, CI 3%-16%) | 25% |
| yolo_ft | 0.89 | 0.93 | 97% | 96% | 2.0 [1.6, 2.5] | 1.5 | 2.8 | 1.3 / 4.4 | 189 | 4 | 7 | 0 of 189 (0%, CI 0%-2%) | 99% |
| yolo_coco | 0.36 | 0.49 | 29% | 49% | 25.4 [24.8, 25.9] | 25.4 | 28.0 | 0.5 / 1.6 | 1 | 97 | 102 | 0 of 1 (0%, CI 0%-79%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 32.9 [32.6, 33.2] | 33.0 | 23.3 |
| A_yolo_ftbox | 98% | 32.5 [32.1, 32.8] | 32.8 | 23.2 |
| B_yolo_ft | 100% | 9.7 [9.3, 10.0] | 10.1 | 0.8 |
| D_existing | 100% | 11.4 [10.5, 12.4] | 9.2 | 1.2 |

### occl_none (n=397)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.5 [1.5, 1.5] | 1.4 | 2.1 | 0.7 / 2.7 | 397 | 0 | 0 | 0 of 397 (0%, CI 0%-1%) | 100% |
| gt | 0.90 | 0.95 | 100% | 100% | 2.2 [2.1, 2.3] | 1.8 | 4.2 | 0.7 / 2.8 | 397 | 0 | 0 | 0 of 397 (0%, CI 0%-1%) | 97% |
| rule | 0.83 | 0.91 | 100% | 100% | 5.2 [4.3, 6.4] | 1.7 | 14.6 | 0.9 / 34.4 | 317 | 77 | 3 | 3 of 317 (1%, CI 0%-3%) | 89% |
| yolo_ft | 0.90 | 0.94 | 97% | 95% | 1.7 [1.6, 1.9] | 1.6 | 2.4 | 0.9 / 3.3 | 375 | 3 | 19 | 0 of 375 (0%, CI 0%-1%) | 100% |
| yolo_coco | 0.53 | 0.60 | 62% | 34% | 10.5 [8.7, 12.2] | 1.8 | 25.3 | 0.6 / 2.2 | 82 | 53 | 262 | 0 of 82 (0%, CI 0%-4%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.0 [32.8, 33.2] | 32.9 | 24.3 |
| A_yolo_ftbox | 97% | 32.7 [32.5, 32.9] | 32.8 | 24.2 |
| B_yolo_ft | 100% | 10.5 [10.4, 10.6] | 10.5 | 0.8 |
| D_existing | 100% | 7.3 [6.7, 8.0] | 4.7 | 1.1 |

### occl_light (n=149)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 1.4 [1.3, 1.5] | 1.3 | 2.1 | 0.9 / 2.8 | 149 | 0 | 0 | 0 of 149 (0%, CI 0%-3%) | 100% |
| gt | 0.90 | 0.94 | 100% | 100% | 2.5 [2.1, 2.9] | 1.8 | 4.9 | 0.8 / 3.0 | 145 | 3 | 1 | 0 of 145 (0%, CI -0%-3%) | 97% |
| rule | 0.60 | 0.75 | 87% | 100% | 40.9 [35.5, 47.0] | 25.6 | 104.8 | 2.5 / 36.3 | 29 | 95 | 25 | 1 of 29 (3%, CI 1%-17%) | 72% |
| yolo_ft | 0.86 | 0.91 | 95% | 95% | 2.3 [1.7, 3.1] | 1.5 | 3.3 | 1.0 / 3.8 | 138 | 3 | 8 | 0 of 138 (0%, CI 0%-3%) | 99% |
| yolo_coco | 0.33 | 0.44 | 16% | 35% | 42.5 [32.2, 54.8] | 27.3 | 145.6 | 0.7 / 31.0 | 3 | 49 | 97 | 0 of 3 (0%, CI 0%-56%) | 100% |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 33.0 [32.1, 34.4] | 32.5 | 25.3 |
| A_yolo_ftbox | 97% | 34.8 [32.8, 37.3] | 32.1 | 25.3 |
| B_yolo_ft | 100% | 9.8 [9.1, 10.7] | 9.4 | 1.6 |
| D_existing | 100% | 34.9 [31.1, 39.2] | 24.6 | 2.5 |

### occl_heavy (n=54)

| mask source | mask IoU | Dice | IoU>=0.5 | pose rate | 3D err mean [95% CI] mm | median | p95 | yaw median/p95 deg | accept | reobserve | reject | accepted with xy err > 10 mm | accepted <= 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gt_exact | 1.00 | 1.00 | 100% | 100% | 3.7 [2.0, 5.7] | 1.2 | 16.5 | 1.1 / 31.1 | 44 | 2 | 8 | 1 of 44 (2%, CI 0%-12%) | 93% |
| gt | 0.86 | 0.92 | 96% | 100% | 6.2 [3.7, 9.1] | 2.2 | 32.1 | 1.5 / 28.2 | 40 | 6 | 8 | 0 of 40 (0%, CI -0%-9%) | 95% |
| rule | 0.45 | 0.61 | 31% | 100% | 73.7 [62.0, 84.5] | 80.1 | 129.8 | 17.4 / 41.3 | 6 | 30 | 18 | 0 of 6 (0%, CI 0%-39%) | 50% |
| yolo_ft | 0.71 | 0.77 | 83% | 70% | 2.5 [1.6, 3.9] | 1.3 | 6.0 | 1.2 / 22.0 | 35 | 0 | 19 | 0 of 35 (0%, CI 0%-10%) | 94% |
| yolo_coco | 0.14 | 0.21 | 4% | 22% | 65.3 [42.0, 90.7] | 45.3 | 140.1 | 5.5 / 38.8 | 0 | 12 | 42 | 0 accepted | n/a |

| box / depth-centroid methods | pose rate | 3D err mean [95% CI] mm | median | yaw median deg |
|---|---|---|---|---|
| A_gtbox | 100% | 55.6 [45.5, 66.8] | 33.2 | 18.9 |
| A_yolo_ftbox | 85% | 50.2 [39.6, 61.9] | 31.9 | 17.5 |
| B_yolo_ft | 100% | 13.5 [10.3, 17.6] | 9.0 | 5.3 |
| D_existing | 98% | 58.1 [48.9, 67.1] | 57.3 | 12.2 |

### by target occlusion (visible pixel fraction: none >= 95%, light >= 60%, heavy < 60%)

| bucket | n | source | 3D err median mm | 3D err mean mm | accept | accepted with xy err > 10 mm |
|---|---|---|---|---|---|---|
| none | 397 | gt_exact | 1.4 | 1.5 | 100% | 0 of 397 |
| none | 397 | gt | 1.8 | 2.2 | 100% | 0 of 397 |
| none | 397 | rule | 1.7 | 5.2 | 80% | 3 of 317 |
| none | 397 | yolo_ft | 1.6 | 1.7 | 94% | 0 of 375 |
| none | 397 | yolo_coco | 1.8 | 10.5 | 21% | 0 of 82 |
| light | 149 | gt_exact | 1.3 | 1.4 | 100% | 0 of 149 |
| light | 149 | gt | 1.8 | 2.5 | 97% | 0 of 145 |
| light | 149 | rule | 25.6 | 40.9 | 19% | 1 of 29 |
| light | 149 | yolo_ft | 1.5 | 2.3 | 93% | 0 of 138 |
| light | 149 | yolo_coco | 27.3 | 42.5 | 2% | 0 of 3 |
| heavy | 54 | gt_exact | 1.2 | 3.7 | 81% | 1 of 44 |
| heavy | 54 | gt | 2.2 | 6.2 | 74% | 0 of 40 |
| heavy | 54 | rule | 80.1 | 73.7 | 11% | 0 of 6 |
| heavy | 54 | yolo_ft | 1.3 | 2.5 | 65% | 0 of 35 |
| heavy | 54 | yolo_coco | 45.3 | 65.3 | 0% | 0 of 0 |

### uncertainty vs actual error (method C, all scenes of this condition)

| source | poses with sigma | median sigma mm | Spearman(err, sigma) | err within 2 sigma | low-sigma half: <= 5 mm / <= 10 mm | high-sigma half: <= 5 mm / <= 10 mm |
|---|---|---|---|---|---|---|
| gt_exact | 600 | 2.4 | 0.26 | 100% | 100% / 100% | 97% / 98% |
| gt | 600 | 2.4 | 0.23 | 96% | 98% / 100% | 91% / 96% |
| rule | 600 | 2.4 | 0.25 | 52% | 51% / 65% | 51% / 60% |
| yolo_ft | 557 | 2.4 | 0.19 | 98% | 99% / 99% | 97% / 99% |
| yolo_coco | 200 | 2.4 | -0.29 | 43% | 31% / 31% | 55% / 55% |

### per-seed mean 3D error (mm) of posed scenes

| source | seeds | mean over seeds | std over seeds |
|---|---|---|---|
| gt_exact | 1.8, 1.6, 1.7, 1.5, 1.7 | 1.7 | 0.1 |
| gt | 3.1, 2.3, 2.5, 2.7, 2.4 | 2.6 | 0.3 |
| rule | 17.8, 17.2, 25.7, 22.0, 18.6 | 20.3 | 3.5 |
| yolo_ft | 2.2, 1.8, 1.7, 1.7, 2.3 | 1.9 | 0.3 |
| yolo_coco | 26.8, 27.5, 18.2, 21.7, 16.0 | 22.0 | 5.1 |
