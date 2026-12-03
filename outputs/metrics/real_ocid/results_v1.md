# Real RGB-D evaluation of the mask stage: OCID (NOT the synthetic benchmark)

670 frames evaluated (stride-sampled table sequences of ARID10, ARID20, YCB10; 90 skipped), objects = instance labels >= 3 with >= 150 px. CIs resample whole sequences (frames within a sequence are correlated). No object poses exist in OCID, so there is no real-data 3D position or yaw error in this file.

| mask source | objects | mask IoU | Dice | recall IoU>=0.5 | centroid shift mm (not a pose error) | merged preds / frame | false positives / frame |
|---|---|---|---|---|---|---|---|
| rule | 4780 | 0.73 [0.72, 0.74] | 0.83 [0.83, 0.84] | 91% [90%, 92%] | 16.7 [15.5, 17.9] | 1.51 | 0.00 |
| yolo_coco | 4780 | 0.28 [0.25, 0.31] | 0.31 [0.28, 0.34] | 30% [27%, 34%] | 23.6 [19.0, 28.8] | 0.47 | 0.28 |
| yolo_synth | 4780 | 0.35 [0.32, 0.38] | 0.45 [0.41, 0.48] | 32% [28%, 37%] | 31.3 [29.0, 33.6] | 0.03 | 4.00 |
| yolo_ocid | 1920 | 0.68 [0.64, 0.72] | 0.76 [0.72, 0.79] | 77% [72%, 82%] | 19.6 [16.6, 22.9] | 0.43 | 0.75 |

### by object condition (IoU mean [CI] / recall IoU>=0.5)

| mask source | isolated | touching | valid depth >= 95% | valid depth 80-95% | valid depth < 80% | small < 1500 px | large >= 1500 px |
|---|---|---|---|---|---|---|---|
| rule | 0.94 / 99% (n=587) | 0.70 / 90% (n=4193) | 0.73 / 91% (n=4780) | n/a | n/a | 0.70 / 86% (n=1461) | 0.75 / 93% (n=3319) |
| yolo_coco | 0.37 / 42% (n=587) | 0.27 / 29% (n=4193) | 0.28 / 30% (n=4780) | n/a | n/a | 0.15 / 16% (n=1461) | 0.34 / 37% (n=3319) |
| yolo_synth | 0.38 / 28% (n=587) | 0.35 / 33% (n=4193) | 0.35 / 32% (n=4780) | n/a | n/a | 0.50 / 54% (n=1461) | 0.29 / 23% (n=3319) |
| yolo_ocid | 0.64 / 76% (n=95) | 0.69 / 77% (n=1825) | 0.68 / 77% (n=1920) | n/a | n/a | 0.68 / 79% (n=570) | 0.69 / 76% (n=1350) |

### by dataset subset (IoU / recall IoU>=0.5)

| mask source | subset | objects | IoU | recall |
|---|---|---|---|---|
| rule | ARID10 | 1200 | 0.73 [0.72, 0.75] | 93% [91%, 94%] |
| rule | ARID20 | 2860 | 0.74 [0.72, 0.75] | 91% [89%, 92%] |
| rule | YCB10 | 720 | 0.71 [0.69, 0.73] | 90% [86%, 93%] |
| yolo_coco | ARID10 | 1200 | 0.26 [0.21, 0.30] | 27% [22%, 32%] |
| yolo_coco | ARID20 | 2860 | 0.30 [0.26, 0.35] | 34% [29%, 39%] |
| yolo_coco | YCB10 | 720 | 0.24 [0.18, 0.29] | 22% [16%, 28%] |
| yolo_synth | ARID10 | 1200 | 0.30 [0.25, 0.36] | 27% [20%, 36%] |
| yolo_synth | ARID20 | 2860 | 0.39 [0.35, 0.43] | 36% [30%, 43%] |
| yolo_synth | YCB10 | 720 | 0.30 [0.25, 0.35] | 25% [19%, 31%] |
| yolo_ocid | ARID10 | 1200 | 0.74 [0.70, 0.77] | 84% [79%, 87%] |
| yolo_ocid | YCB10 | 720 | 0.60 [0.52, 0.67] | 66% [56%, 76%] |

### real depth statistics (Asus Xtion, over evaluated frames)

* invalid (zero / out of range) depth inside object pixels: 0.0% (whole image: 11.4%)
* flying pixels removed by `clean_depth` (whole image): 0.02%
* valid depth inside object pixels after filtering: 99.9%
* the synthetic benchmark assumed 2% holes (moderate) and 8% (heavy); compare with the first line.
