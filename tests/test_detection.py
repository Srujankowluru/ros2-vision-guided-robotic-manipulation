"""Detection data structures, validation, visualisation and YOLO inference."""
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO

from vision_manipulation.detection import Detection, draw_detections, validate_detection

COCO_WEIGHTS = REPO / 'models' / 'yolo11n.pt'
TUNED_WEIGHTS = REPO / 'models' / 'pick_place_yolo11n.pt'
VAL_DIR = REPO / 'data' / 'pick_place_yolo' / 'images' / 'val'


def test_detection_geometry():
    d = Detection('red_cube', 0.8, 10, 20, 50, 100)
    assert d.center == (30, 60) and d.width == 40 and d.height == 80
    assert d.to_dict()['label'] == 'red_cube'


@pytest.mark.parametrize('det,ok', [
    (Detection('a', 0.9, 10, 10, 50, 50), True),
    (Detection('a', 0.1, 10, 10, 50, 50), False),
    (Detection('a', 0.9, 50, 10, 10, 50), False),
    (Detection('a', 0.9, 700, 10, 800, 50), False),
    (Detection('a', 0.9, 10, 10, 12, 12), False),
    (Detection('a', float('inf'), 10, 10, 50, 50), False),
])
def test_validate_detection(det, ok):
    assert validate_detection(det, 640, 480, min_confidence=0.5, min_size_px=5)[0] is ok


def test_draw_detections_does_not_modify_input():
    img = np.zeros((120, 160, 3), np.uint8)
    out = draw_detections(img, [Detection('red_cube', 0.87, 20, 30, 80, 90)])
    assert img.sum() == 0 and out.shape == img.shape and out.sum() > 0


def _ultralytics():
    return pytest.importorskip('ultralytics')


@pytest.mark.skipif(not COCO_WEIGHTS.exists(), reason='models/yolo11n.pt not downloaded')
def test_pretrained_yolo_detects_bus():
    import cv2
    ul = _ultralytics()
    from vision_manipulation.detection import YoloDetector
    image = cv2.imread(str(Path(ul.__file__).parent / 'assets' / 'bus.jpg'))
    dets = YoloDetector(COCO_WEIGHTS, confidence=0.4).detect(image)
    labels = [d.label for d in dets]
    assert 'bus' in labels and labels.count('person') >= 3
    assert all(0.0 <= d.confidence <= 1.0 for d in dets)


def test_detector_rejects_bad_input():
    _ultralytics()
    if not COCO_WEIGHTS.exists():
        pytest.skip('models/yolo11n.pt not downloaded')
    from vision_manipulation.detection import YoloDetector
    with pytest.raises(ValueError):
        YoloDetector(COCO_WEIGHTS).detect(np.zeros((10, 10), np.uint8))


@pytest.mark.skipif(not (TUNED_WEIGHTS.exists() and VAL_DIR.exists()),
                    reason='fine-tuned weights or simulated validation set not available')
def test_finetuned_yolo_detects_cubes_on_heldout_render():
    import cv2
    _ultralytics()
    from vision_manipulation.detection import YoloDetector
    det = YoloDetector(TUNED_WEIGHTS, confidence=0.5)
    labels_dir = VAL_DIR.parent.parent / 'labels' / 'val'
    names = ['red_cube', 'green_cube', 'blue_cube']
    hits = total = 0
    for img_path in sorted(VAL_DIR.glob('*.png'))[:10]:
        truth = {names[int(line.split()[0])]
                 for line in (labels_dir / f'{img_path.stem}.txt').read_text().splitlines() if line}
        found = {d.label for d in det.detect(cv2.imread(str(img_path)))}
        hits += len(truth & found)
        total += len(truth)
    assert total > 0 and hits / total >= 0.9
