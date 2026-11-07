import cv2
import numpy as np
import pytest
from image_processing import order_points, warp_document, detect_document, enhance_document, scan_document


def sample():
    image = np.full((600, 800, 3), (65, 80, 95), dtype=np.uint8)
    quad = np.array([[160, 80], [650, 110], [600, 520], [120, 480]], dtype=np.int32)
    cv2.fillConvexPoly(image, quad, (245, 245, 245))
    cv2.polylines(image, [quad], True, (15, 15, 15), 7)
    for i in range(7):
        cv2.line(image, (205, 175 + 36 * i), (535, 190 + 31 * i), (45, 45, 45), 3)
    return image


def test_corner_order():
    pts = np.array([[90, 90], [10, 10], [10, 90], [90, 10]], dtype=np.float32)
    assert np.array_equal(order_points(pts), np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32))


def test_warp_dimensions():
    img = np.zeros((100, 120, 3), np.uint8)
    warped = warp_document(img, np.array([[10, 10], [110, 10], [110, 90], [10, 90]]))
    assert warped.shape[:2] == (80, 100)


def test_document_detection():
    pts, edges = detect_document(sample())
    assert pts is not None and pts.shape == (4, 2)
    assert edges.shape == (600, 800)


@pytest.mark.parametrize('mode', ['Adaptive B&W', 'Enhanced color', 'Grayscale', 'Original color'])
def test_modes(mode):
    out = enhance_document(sample(), mode)
    assert out.size > 0
    if mode == 'Adaptive B&W':
        assert set(np.unique(out)).issubset({0, 255})


def test_full_pipeline():
    result = scan_document(sample())
    assert result.detected
    assert result.enhanced.ndim == 2


def test_no_document_fallback():
    blank = np.full((200, 300, 3), 120, np.uint8)
    result = scan_document(blank)
    assert not result.detected
    assert result.corrected.shape == blank.shape


def test_invalid_input():
    with pytest.raises(ValueError):
        scan_document(np.zeros((5, 5), dtype=np.uint8))
