# Detector -> mask cascade on REAL RGB-D: YCB-Video BOP-19 test keyframes (never trained on)

900 frames evaluated (0 skipped: no table plane or no object >= 150 px). Mask-level evaluation only: no object poses are used, so there is no 3D position or yaw error in this file. CIs resample whole sequences/scenes. Not pooled with any other dataset. Valid depth inside object pixels after `clean_depth`: 82.4% (mean over frames).

## Detection (class-agnostic, box IoU >= 0.5)

| box source | GT objects | AP50 | precision | recall | false positives / frame | mean box IoU of TPs | FP boxes that got a learned mask | FP boxes that got a rule mask |
|---|---|---|---|---|---|---|---|---|
| det | 4125 | 0.532 | 0.281 | 0.807 | 9.46 | 0.811 | 4892 | 7436 |
| det_coco | 4125 | 0.361 | 0.514 | 0.337 | 1.46 | 0.906 | 815 | 1256 |
| segbox | 4125 | 0.553 | 0.325 | 0.839 | 8.00 | 0.804 | 7199 | 6417 |

Precision and recall at confidence >= 0.25 (the cascade's operating point); AP50 over confidence >= 0.05. `segbox` is the segmenter used as its own detector (single stage, confidence >= 0.25).

## Mask quality per object (IoU = 0 when the detector missed the object)

| box source + mask source | objects | mask IoU [95% CI] | recall at mask IoU >= 0.5 | ok / mask failed / detector missed | centroid shift mm (not a pose error) | touching: IoU | isolated: IoU |
|---|---|---|---|---|---|---|---|
| gtbox+oracle | 4125 | 1.00 [1.00, 1.00] | 100% [100%, 100%] | 4125 / 0 / 0 | 0.0 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| gtbox+rule | 4125 | 0.61 [0.58, 0.64] | 73% [64%, 80%] | 2994 / 1131 / 0 | 21.7 | 0.60 [0.58, 0.63] | 0.67 [0.54, 0.80] |
| gtbox+learned | 4125 | 0.67 [0.62, 0.73] | 77% [69%, 85%] | 3176 / 949 / 0 | 21.5 | 0.66 [0.61, 0.71] | 0.75 [0.64, 0.85] |
| det+oracle | 4125 | 0.81 [0.75, 0.86] | 81% [75%, 86%] | 3328 / 0 / 797 | 0.0 | 0.79 [0.73, 0.86] | 0.90 [0.78, 0.99] |
| det+rule | 4125 | 0.51 [0.46, 0.56] | 64% [57%, 72%] | 2632 / 696 / 797 | 17.3 | 0.51 [0.46, 0.55] | 0.56 [0.43, 0.68] |
| det+learned | 4125 | 0.61 [0.54, 0.67] | 71% [62%, 79%] | 2913 / 415 / 797 | 16.7 | 0.59 [0.53, 0.66] | 0.69 [0.56, 0.81] |
| det_coco+oracle | 4125 | 0.34 [0.26, 0.41] | 34% [26%, 41%] | 1390 / 0 / 2735 | 0.0 | 0.31 [0.22, 0.38] | 0.55 [0.34, 0.79] |
| det_coco+rule | 4125 | 0.24 [0.18, 0.30] | 30% [22%, 38%] | 1237 / 153 / 2735 | 13.9 | 0.21 [0.15, 0.27] | 0.43 [0.23, 0.65] |
| det_coco+learned | 4125 | 0.26 [0.20, 0.33] | 31% [23%, 38%] | 1267 / 123 / 2735 | 12.0 | 0.24 [0.17, 0.30] | 0.45 [0.27, 0.64] |
| segbox+oracle | 4125 | 0.84 [0.78, 0.90] | 84% [78%, 90%] | 3462 / 0 / 663 | 0.0 | 0.82 [0.75, 0.89] | 0.99 [0.97, 1.00] |
| segbox+rule | 4125 | 0.53 [0.48, 0.58] | 66% [58%, 73%] | 2722 / 740 / 663 | 17.8 | 0.52 [0.48, 0.57] | 0.63 [0.49, 0.75] |
| segbox+learned | 4125 | 0.64 [0.58, 0.71] | 76% [67%, 84%] | 3125 / 337 / 663 | 16.7 | 0.63 [0.56, 0.69] | 0.75 [0.64, 0.85] |

## Where the IoU is lost: detector vs segmentation

| cascade | end-to-end IoU | IoU with true boxes | lost to segmentation | lost to the detector | objects missed by detector | detected but mask failed | ok | oracle mask behind these boxes |
|---|---|---|---|---|---|---|---|---|
| det+rule | 0.51 | 0.61 | 0.39 | 0.10 | 19% | 17% | 64% | 0.81 |
| det_coco+rule | 0.24 | 0.61 | 0.39 | 0.37 | 66% | 4% | 30% | 0.34 |
| det+learned | 0.61 | 0.67 | 0.33 | 0.06 | 19% | 10% | 71% | 0.81 |
| det_coco+learned | 0.26 | 0.67 | 0.33 | 0.41 | 66% | 3% | 31% | 0.34 |

"Lost to segmentation" is what the mask source loses even with perfect boxes; "lost to the detector" is the extra loss when the same mask source is put behind detected boxes. The oracle-mask column is the ceiling a perfect segmenter would reach behind these boxes (it equals the detector recall).

## By subset

| subset | cell | objects | IoU | recall IoU >= 0.5 |
|---|---|---|---|---|
| YCBV | det+learned | 4125 | 0.61 [0.54, 0.67] | 71% [62%, 79%] |
| YCBV | det+oracle | 4125 | 0.81 [0.75, 0.86] | 81% [75%, 86%] |
| YCBV | det+rule | 4125 | 0.51 [0.46, 0.56] | 64% [57%, 72%] |
| YCBV | gtbox+learned | 4125 | 0.67 [0.62, 0.73] | 77% [69%, 85%] |
| YCBV | gtbox+oracle | 4125 | 1.00 [1.00, 1.00] | 100% [100%, 100%] |
| YCBV | gtbox+rule | 4125 | 0.61 [0.58, 0.64] | 73% [64%, 80%] |
| YCBV | segbox+learned | 4125 | 0.64 [0.58, 0.71] | 76% [67%, 84%] |
| YCBV | segbox+oracle | 4125 | 0.84 [0.78, 0.90] | 84% [78%, 90%] |
| YCBV | segbox+rule | 4125 | 0.53 [0.48, 0.58] | 66% [58%, 73%] |
