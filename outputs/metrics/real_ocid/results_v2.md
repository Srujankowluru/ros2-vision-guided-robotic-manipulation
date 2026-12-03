# Real RGB-D evaluation of the mask stage: OCID (NOT the synthetic benchmark)

670 frames evaluated (stride-sampled table sequences of ARID10, ARID20, YCB10; 90 skipped), objects = instance labels >= 3 with >= 150 px. CIs resample whole sequences (frames within a sequence are correlated). No object poses exist in OCID, so there is no real-data 3D position or yaw error in this file.

| mask source | objects | mask IoU | Dice | recall IoU>=0.5 | centroid shift mm (not a pose error) | merged preds / frame | false positives / frame |
|---|---|---|---|---|---|---|---|
| rule | 4780 | 0.73 [0.72, 0.74] | 0.83 [0.83, 0.84] | 91% [90%, 92%] | 16.7 [15.5, 17.9] | 1.51 | 0.00 |
| yolo_coco | 4780 | 0.39 [0.35, 0.42] | 0.43 [0.39, 0.46] | 43% [39%, 47%] | 15.6 [13.6, 18.2] | 0.57 | 0.51 |
| yolo_synth | 4780 | 0.36 [0.33, 0.39] | 0.45 [0.42, 0.48] | 33% [29%, 38%] | 30.9 [28.5, 33.5] | 0.03 | 4.22 |
| yolo_ocid | 1920 | 0.72 [0.68, 0.76] | 0.79 [0.75, 0.83] | 80% [75%, 85%] | 16.3 [13.8, 19.1] | 0.44 | 0.91 |

### by object condition (IoU mean [CI] / recall IoU>=0.5)

| mask source | isolated | touching | valid depth >= 95% | valid depth 80-95% | valid depth < 80% | small < 1500 px | large >= 1500 px |
|---|---|---|---|---|---|---|---|
| rule | 0.94 / 99% (n=587) | 0.70 / 90% (n=4193) | 0.73 / 91% (n=4780) | n/a | n/a | 0.70 / 86% (n=1461) | 0.75 / 93% (n=3319) |
| yolo_coco | 0.44 / 50% (n=587) | 0.38 / 42% (n=4193) | 0.39 / 43% (n=4780) | n/a | n/a | 0.36 / 42% (n=1461) | 0.40 / 43% (n=3319) |
| yolo_synth | 0.38 / 28% (n=587) | 0.36 / 34% (n=4193) | 0.36 / 33% (n=4780) | n/a | n/a | 0.52 / 56% (n=1461) | 0.29 / 23% (n=3319) |
| yolo_ocid | 0.67 / 77% (n=95) | 0.72 / 80% (n=1825) | 0.72 / 80% (n=1920) | n/a | n/a | 0.71 / 81% (n=570) | 0.72 / 80% (n=1350) |

### by dataset subset (IoU / recall IoU>=0.5)

| mask source | subset | objects | IoU | recall |
|---|---|---|---|---|
| rule | ARID10 | 1200 | 0.73 [0.72, 0.75] | 93% [91%, 94%] |
| rule | ARID20 | 2860 | 0.74 [0.72, 0.75] | 91% [89%, 92%] |
| rule | YCB10 | 720 | 0.71 [0.69, 0.73] | 90% [86%, 93%] |
| yolo_coco | ARID10 | 1200 | 0.38 [0.33, 0.44] | 42% [35%, 48%] |
| yolo_coco | ARID20 | 2860 | 0.42 [0.38, 0.47] | 47% [41%, 53%] |
| yolo_coco | YCB10 | 720 | 0.25 [0.19, 0.32] | 26% [19%, 33%] |
| yolo_synth | ARID10 | 1200 | 0.31 [0.25, 0.37] | 28% [20%, 36%] |
| yolo_synth | ARID20 | 2860 | 0.39 [0.35, 0.44] | 37% [31%, 44%] |
| yolo_synth | YCB10 | 720 | 0.31 [0.26, 0.36] | 26% [20%, 31%] |
| yolo_ocid | ARID10 | 1200 | 0.78 [0.75, 0.81] | 89% [85%, 92%] |
| yolo_ocid | YCB10 | 720 | 0.61 [0.54, 0.68] | 66% [56%, 75%] |

### real depth statistics (Asus Xtion, over evaluated frames)

* invalid (zero / out of range) depth inside object pixels: 0.0% (whole image: 11.4%)
* flying pixels removed by `clean_depth` (whole image): 0.02%
* valid depth inside object pixels after filtering: 99.9%
* the synthetic benchmark assumed 2% holes (moderate) and 8% (heavy); compare with the first line.
