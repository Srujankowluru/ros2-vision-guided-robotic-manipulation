# Detector -> mask cascade on REAL RGB-D: OCID ARID10 + YCB10 (held out from all OCID training)

320 frames evaluated (64 skipped: no table plane or no object >= 150 px). Mask-level evaluation only: no object poses are used, so there is no 3D position or yaw error in this file. CIs resample whole sequences/scenes. Not pooled with any other dataset. Valid depth inside object pixels after `clean_depth`: 99.9% (mean over frames).

## Detection (class-agnostic, box IoU >= 0.5)

| box source | GT objects | AP50 | precision | recall | false positives / frame | mean box IoU of TPs | FP boxes that got a learned mask | FP boxes that got a rule mask |
|---|---|---|---|---|---|---|---|---|
| det | 1920 | 0.811 | 0.736 | 0.829 | 1.79 | 0.870 | 299 | 490 |
| det_coco | 1920 | 0.451 | 0.846 | 0.258 | 0.28 | 0.876 | 32 | 83 |
| segbox | 1920 | 0.762 | 0.763 | 0.811 | 1.51 | 0.865 | 484 | 426 |

Precision and recall at confidence >= 0.25 (the cascade's operating point); AP50 over confidence >= 0.05. `segbox` is the segmenter used as its own detector (single stage, confidence >= 0.25).

## Mask quality per object (IoU = 0 when the detector missed the object)

| box source + mask source | objects | mask IoU [95% CI] | recall at mask IoU >= 0.5 | ok / mask failed / detector missed | centroid shift mm (not a pose error) | touching: IoU | isolated: IoU |
|---|---|---|---|---|---|---|---|
| gtbox+oracle | 1920 | 1.00 [1.00, 1.00] | 100% [100%, 100%] | 1920 / 0 / 0 | 0.0 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| gtbox+rule | 1920 | 0.73 [0.71, 0.74] | 92% [90%, 93%] | 1758 / 162 / 0 | 17.0 | 0.71 [0.70, 0.72] | 0.97 [0.97, 0.98] |
| gtbox+learned | 1920 | 0.71 [0.67, 0.75] | 80% [75%, 85%] | 1534 / 386 / 0 | 13.6 | 0.71 [0.67, 0.75] | 0.67 [0.53, 0.77] |
| det+oracle | 1920 | 0.83 [0.78, 0.87] | 83% [78%, 87%] | 1592 / 0 / 328 | 0.0 | 0.83 [0.78, 0.87] | 0.79 [0.64, 0.90] |
| det+rule | 1920 | 0.61 [0.57, 0.65] | 76% [71%, 81%] | 1461 / 131 / 328 | 16.8 | 0.60 [0.56, 0.64] | 0.77 [0.62, 0.88] |
| det+learned | 1920 | 0.66 [0.61, 0.71] | 76% [71%, 81%] | 1456 / 136 / 328 | 11.5 | 0.66 [0.61, 0.71] | 0.65 [0.52, 0.76] |
| det_coco+oracle | 1920 | 0.26 [0.21, 0.31] | 26% [21%, 31%] | 496 / 0 / 1424 | 0.0 | 0.26 [0.21, 0.31] | 0.24 [0.14, 0.37] |
| det_coco+rule | 1920 | 0.20 [0.16, 0.24] | 25% [20%, 30%] | 481 / 15 / 1424 | 14.3 | 0.20 [0.16, 0.24] | 0.24 [0.13, 0.35] |
| det_coco+learned | 1920 | 0.21 [0.17, 0.26] | 24% [19%, 29%] | 458 / 38 / 1424 | 9.4 | 0.21 [0.17, 0.26] | 0.15 [0.08, 0.23] |
| segbox+oracle | 1920 | 0.81 [0.77, 0.86] | 81% [77%, 86%] | 1557 / 0 / 363 | 0.0 | 0.81 [0.77, 0.86] | 0.77 [0.61, 0.89] |
| segbox+rule | 1920 | 0.59 [0.56, 0.63] | 74% [69%, 79%] | 1422 / 135 / 363 | 17.0 | 0.59 [0.55, 0.62] | 0.75 [0.59, 0.86] |
| segbox+learned | 1920 | 0.68 [0.64, 0.72] | 78% [73%, 83%] | 1505 / 52 / 363 | 10.4 | 0.68 [0.64, 0.73] | 0.66 [0.53, 0.76] |

## Where the IoU is lost: detector vs segmentation

| cascade | end-to-end IoU | IoU with true boxes | lost to segmentation | lost to the detector | objects missed by detector | detected but mask failed | ok | oracle mask behind these boxes |
|---|---|---|---|---|---|---|---|---|
| det+rule | 0.61 | 0.73 | 0.27 | 0.12 | 17% | 7% | 76% | 0.83 |
| det_coco+rule | 0.20 | 0.73 | 0.27 | 0.53 | 74% | 1% | 25% | 0.26 |
| det+learned | 0.66 | 0.71 | 0.29 | 0.05 | 17% | 7% | 76% | 0.83 |
| det_coco+learned | 0.21 | 0.71 | 0.29 | 0.50 | 74% | 2% | 24% | 0.26 |

"Lost to segmentation" is what the mask source loses even with perfect boxes; "lost to the detector" is the extra loss when the same mask source is put behind detected boxes. The oracle-mask column is the ceiling a perfect segmenter would reach behind these boxes (it equals the detector recall).

## By subset

| subset | cell | objects | IoU | recall IoU >= 0.5 |
|---|---|---|---|---|
| ARID10 | det+learned | 1200 | 0.74 [0.70, 0.77] | 85% [80%, 88%] |
| ARID10 | det+oracle | 1200 | 0.91 [0.88, 0.94] | 91% [88%, 94%] |
| ARID10 | det+rule | 1200 | 0.68 [0.65, 0.71] | 85% [81%, 89%] |
| ARID10 | gtbox+learned | 1200 | 0.78 [0.75, 0.81] | 88% [84%, 92%] |
| ARID10 | gtbox+oracle | 1200 | 1.00 [1.00, 1.00] | 100% [100%, 100%] |
| ARID10 | gtbox+rule | 1200 | 0.73 [0.72, 0.75] | 93% [91%, 94%] |
| ARID10 | segbox+learned | 1200 | 0.75 [0.72, 0.79] | 86% [82%, 90%] |
| ARID10 | segbox+oracle | 1200 | 0.88 [0.85, 0.92] | 88% [85%, 92%] |
| ARID10 | segbox+rule | 1200 | 0.66 [0.63, 0.69] | 82% [77%, 86%] |
| YCB10 | det+learned | 720 | 0.53 [0.44, 0.61] | 61% [51%, 70%] |
| YCB10 | det+oracle | 720 | 0.69 [0.60, 0.77] | 69% [60%, 77%] |
| YCB10 | det+rule | 720 | 0.50 [0.42, 0.56] | 61% [52%, 69%] |
| YCB10 | gtbox+learned | 720 | 0.59 [0.51, 0.67] | 66% [56%, 75%] |
| YCB10 | gtbox+oracle | 720 | 1.00 [1.00, 1.00] | 100% [100%, 100%] |
| YCB10 | gtbox+rule | 720 | 0.71 [0.69, 0.73] | 90% [86%, 93%] |
| YCB10 | segbox+learned | 720 | 0.56 [0.47, 0.64] | 65% [55%, 74%] |
| YCB10 | segbox+oracle | 720 | 0.69 [0.60, 0.77] | 69% [60%, 77%] |
| YCB10 | segbox+rule | 720 | 0.49 [0.42, 0.55] | 61% [51%, 69%] |
