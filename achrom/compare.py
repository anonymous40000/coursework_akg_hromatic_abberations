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


def opencv_undistort(frame_bgr, k1, k2):
    height, width = frame_bgr.shape[:2]
    focal = 0.5 * float(np.hypot(width, height))
    matrix = np.array(
        [[focal, 0.0, (width - 1) / 2.0], [0.0, focal, (height - 1) / 2.0], [0.0, 0.0, 1.0]]
    )
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, np.array([k1, k2, 0.0, 0.0]), None, matrix,
        (width, height), cv2.CV_32FC1,
    )
    out = frame_bgr.copy()
    for index in (0, 2):
        out[:, :, index] = cv2.remap(
            frame_bgr[:, :, index], map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def _channel_residual(frame_bgr, index, patch=PATCH):
    reference = frame_bgr[:, :, 1]
    height, width = reference.shape
    size = int(min(patch, height // 2, width // 2))
    values = []
    for y in (0, height - size):
        for x in (0, width - size):
            distance, response = _window_shift(
                reference[y:y + size, x:x + size],
                frame_bgr[y:y + size, x:x + size, index],
            )
            if response >= MIN_RESPONSE:
                values.append(distance)
    return float(np.mean(values)) if values else float("nan")


def fit_opencv_coefficients(frame_bgr):
    pairs = []
    for index in (0, 2):
        best = (float("inf"), 0.0, 0.0)
        step = 0.05
        k1_range = np.linspace(-0.10, 0.10, 9)
        k2_range = np.linspace(-0.30, 0.30, 9)
        for k1 in k1_range:
            for k2 in k2_range:
                value = _channel_residual(
                    opencv_undistort(frame_bgr, k1, k2), index
                )
                if value == value and value < best[0]:
                    best = (value, k1, k2)
        for _ in range(3):
            k1, k2 = best[1], best[2]
            for k1_try in (k1 - step, k1, k1 + step):
                for k2_try in (k2 - step, k2, k2 + step):
                    value = _channel_residual(
                        opencv_undistort(frame_bgr, k1_try, k2_try), index
                    )
                    if value == value and value < best[0]:
                        best = (value, k1_try, k2_try)
            step *= 0.25
        pairs.append((best[1], best[2]))
    return pairs


def opencv_baseline(frame_bgr):
    pairs = fit_opencv_coefficients(frame_bgr)
    out = frame_bgr.copy()
    for index, (k1, k2) in zip((0, 2), pairs):
        out[:, :, index] = opencv_undistort(frame_bgr, k1, k2)[:, :, index]
    return out


def compare(frame_bgr, k_blue=0.010, k_red=-0.006, spin=0.0):
    corrupted = apply_ca_remap(frame_bgr, k_blue, k_red, spin)
    ours, _ = correct_auto(corrupted)
    baseline = correct_global_shift(corrupted)
    undistorted = opencv_baseline(corrupted)
    return {
        "before": corner_residual(corrupted),
        "ours": corner_residual(ours),
        "baseline": corner_residual(baseline),
        "opencv_undistort": corner_residual(undistorted),
        "opencv_coefficients": fit_opencv_coefficients(corrupted),
    }
