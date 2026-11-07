"""Classical computer vision document detection and enhancement."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class ScanResult:
    original: np.ndarray
    edges: np.ndarray
    preview: np.ndarray
    corrected: np.ndarray
    enhanced: np.ndarray
    detected: bool


def order_points(points: np.ndarray) -> np.ndarray:
    """Return quadrilateral corners in TL, TR, BR, BL order."""
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    diff = np.diff(p, axis=1).ravel()
    indices = [int(np.argmin(s)), int(np.argmin(diff)), int(np.argmax(s)), int(np.argmax(diff))]
    if len(set(indices)) == 4:
        return p[indices]
    # Robust fallback for symmetric shapes where sums/differences tie.
    y_sorted = p[np.argsort(p[:, 1])]
    top = y_sorted[:2][np.argsort(y_sorted[:2, 0])]
    bottom = y_sorted[2:][np.argsort(y_sorted[2:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def warp_document(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    tl, tr, br, bl = rect
    width = max(int(round(np.linalg.norm(br - bl))), int(round(np.linalg.norm(tr - tl))))
    height = max(int(round(np.linalg.norm(tr - br))), int(round(np.linalg.norm(tl - bl))))
    if width < 2 or height < 2:
        raise ValueError('Document corners produce an invalid output size.')
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def detect_document(image: np.ndarray):
    """Find the largest plausible four-corner document; return (points, edges)."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a BGR color image.')
    height, width = image.shape[:2]
    scale = min(1.0, 900.0 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 55, 160)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0] * small.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        if cv2.contourArea(contour) < 0.08 * area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32) / scale, cv2.resize(edges, (width, height))
    return None, cv2.resize(edges, (width, height))


def enhance_document(image: np.ndarray, mode: str = 'Adaptive B&W') -> np.ndarray:
    if mode == 'Original color':
        return image.copy()
    if mode == 'Enhanced color':
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == 'Grayscale':
        return gray
    if mode == 'Adaptive B&W':
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, 12)
    raise ValueError(f'Unknown enhancement mode: {mode}')


def scan_document(image: np.ndarray, mode: str = 'Adaptive B&W') -> ScanResult:
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Please provide a nonempty BGR image.')
    points, edges = detect_document(image)
    preview = image.copy()
    detected = points is not None
    if detected:
        cv2.polylines(preview, [points.astype(np.int32)], True, (0, 200, 0), 4)
        corrected = warp_document(image, points)
    else:
        corrected = image.copy()  # Explicit fallback: no geometric correction.
    enhanced = enhance_document(corrected, mode)
    return ScanResult(image, edges, preview, corrected, enhanced, detected)
