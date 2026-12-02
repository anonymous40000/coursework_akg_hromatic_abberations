import cv2
import numpy as np

from .auto import correct_auto

GRID = 3
PATCH = 192
MIN_RESPONSE = 0.05


def apply_ca_remap(frame_bgr, k_blue, k_red, spin=0.0):
    height, width = frame_bgr.shape[:2]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xs - cx
    dy = ys - cy
    radius = (cx * cx + cy * cy) or 1.0
    r2 = (dx * dx + dy * dy) / radius
    angle = np.deg2rad(spin)
    out = frame_bgr.copy()
    for index, k in ((0, k_blue), (2, k_red)):
        scale = 1.0 + k * (0.5 * r2 + 0.5 * r2 * r2)
        sx = scale
        sy = scale * (1.0 + 0.25 * k)
        cos_a, sin_a = np.cos(angle * (1.0 + k)), np.sin(angle * (1.0 + k))
        rx = dx * cos_a - dy * sin_a
        ry = dx * sin_a + dy * cos_a
        map_x = (cx + rx / sx).astype(np.float32)
        map_y = (cy + ry / sy).astype(np.float32)
        out[:, :, index] = cv2.remap(
            frame_bgr[:, :, index], map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def _window_shift(first, second):
    window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_64F)
    (dx, dy), response = cv2.phaseCorrelate(
        first.astype(np.float64), second.astype(np.float64), window
    )
    return float(np.hypot(dx, dy)), float(response)


def corner_residual(frame_bgr, patch=PATCH):
    reference = frame_bgr[:, :, 1]
    height, width = reference.shape
    size = int(min(patch, height // 2, width // 2))
    values = []
    for y in (0, height - size):
        for x in (0, width - size):
            patch_ref = reference[y:y + size, x:x + size]
            for index in (0, 2):
                patch_ch = frame_bgr[y:y + size, x:x + size, index]
                distance, response = _window_shift(patch_ref, patch_ch)
                if response >= MIN_RESPONSE:
                    values.append(distance)
    if not values:
        return float("nan")
    return float(np.mean(values))


def correct_global_shift(frame_bgr):
    height, width = frame_bgr.shape[:2]
    reference = frame_bgr[:, :, 1]
    out = frame_bgr.copy()
    for index in (0, 2):
        (dx, dy), _ = cv2.phaseCorrelate(
            reference.astype(np.float64),
            frame_bgr[:, :, index].astype(np.float64),
        )
        matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
        out[:, :, index] = cv2.warpAffine(
            frame_bgr[:, :, index], matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def compare(frame_bgr, k_blue=0.010, k_red=-0.006, spin=0.0):
    corrupted = apply_ca_remap(frame_bgr, k_blue, k_red, spin)
    ours, _ = correct_auto(corrupted)
    baseline = correct_global_shift(corrupted)
    return {
        "before": corner_residual(corrupted),
        "ours": corner_residual(ours),
        "baseline": corner_residual(baseline),
    }
