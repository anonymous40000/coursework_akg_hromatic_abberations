from __future__ import annotations

import time

import cv2
import numpy as np

MAX_SIGMA = 1.2
MIN_SIGMA = 0.2
EST_WIDTH = 512
SIGMA_STEP = 0.1
SMALL_IMAGE_PIXELS = 2_000_000
RL_ITERATIONS_SMALL = 12
RL_ITERATIONS_LARGE = 6
RL_EPS = 1e-3


def _select_patch(channel, reference):
    height, width = reference.shape
    tile_h, tile_w = min(height, EST_WIDTH), min(width, EST_WIDTH)
    if tile_h == height and tile_w == width:
        return channel.astype(np.float32), reference.astype(np.float32)
    best, best_score = (0, 0), -1.0
    for y in range(0, height - tile_h + 1, EST_WIDTH):
        for x in range(0, width - tile_w + 1, EST_WIDTH):
            score = float(cv2.Laplacian(
                reference[y:y + tile_h, x:x + tile_w], cv2.CV_32F
            ).var())
            if score > best_score:
                best, best_score = (y, x), score
    y, x = best
    return (channel[y:y + tile_h, x:x + tile_w].astype(np.float32),
            reference[y:y + tile_h, x:x + tile_w].astype(np.float32))


def estimate_sigma(channel, reference, max_sigma=MAX_SIGMA):
    if channel.shape != reference.shape:
        raise ValueError("Каналы должны совпадать по размеру")
    channel_small, reference_small = _select_patch(channel, reference)
    channel_small = channel_small - channel_small.mean()
    reference_small = reference_small - reference_small.mean()

    best_error = np.inf
    best_sigma = 0.0
    for sigma in np.arange(0.0, max_sigma + 1e-9, SIGMA_STEP):
        blurred = reference_small if sigma == 0.0 else cv2.GaussianBlur(
            reference_small, (0, 0), sigma
        )
        energy = float(np.sum(blurred * blurred))
        if energy <= 0.0:
            continue
        scale = float(np.sum(channel_small * blurred)) / energy
        error = float(np.sum((channel_small - scale * blurred) ** 2))
        if error < best_error:
            best_error, best_sigma = error, sigma
    return float(best_sigma)


def _gaussian_kernel(sigma):
    radius = max(int(np.ceil(3.0 * sigma)), 1)
    taps = cv2.getGaussianKernel(2 * radius + 1, sigma)
    return (taps @ taps.T).astype(np.float64)


def _centered_padded(kernel, shape):
    padded = np.zeros(shape, np.float64)
    height, width = kernel.shape
    padded[:height, :width] = kernel
    return np.roll(padded, (-(height // 2), -(width // 2)), axis=(0, 1))


def _richardson_lucy(channel, kernel, iterations):
    pad = max(kernel.shape) // 2 + 2
    padded = np.pad(channel.astype(np.float32), pad, mode="reflect").astype(np.float64)
    otf = np.fft.rfft2(_centered_padded(kernel, padded.shape))
    adjoint = np.conj(otf)
    estimate = padded.copy()
    for _ in range(iterations):
        blurred = np.fft.irfft2(np.fft.rfft2(estimate) * otf, s=padded.shape)
        ratio = padded / np.maximum(blurred, RL_EPS)
        correction = np.fft.irfft2(np.fft.rfft2(ratio) * adjoint, s=padded.shape)
        estimate *= correction
        np.clip(estimate, 0.0, 255.0, out=estimate)
    result = estimate[pad:-pad, pad:-pad]
    return np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)


def _sharpness_ratio(channel, reference):
    ref = float(cv2.Laplacian(reference.astype(np.float32), cv2.CV_32F).var())
    if ref <= 0.0:
        return 1.0
    return float(cv2.Laplacian(channel.astype(np.float32), cv2.CV_32F).var()) / ref


def _validate_frame(frame):
    if not isinstance(frame, np.ndarray):
        raise TypeError("Ожидается изображение numpy.ndarray")
    if frame.dtype != np.uint8:
        raise TypeError("Изображение должно иметь тип uint8")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Ожидается цветное изображение BGR с тремя каналами")


def correct_axial(frame, max_sigma=MAX_SIGMA):
    started = time.perf_counter()
    _validate_frame(frame)

    pixels = frame.shape[0] * frame.shape[1]
    iterations = RL_ITERATIONS_SMALL if pixels <= SMALL_IMAGE_PIXELS else RL_ITERATIONS_LARGE
    reference = frame[:, :, 1]
    output = frame.copy()
    sigmas = {}
    accepted = {}
    ratios = {}
    for index, name in ((0, "b"), (2, "r")):
        sigma = estimate_sigma(frame[:, :, index], reference, max_sigma)
        sigmas[name] = sigma
        before = _sharpness_ratio(frame[:, :, index], reference)
        after = before
        ok = False
        if sigma >= MIN_SIGMA:
            kernel = _gaussian_kernel(sigma)
            corrected = _richardson_lucy(
                frame[:, :, index], kernel, iterations
            )
            after = _sharpness_ratio(corrected, reference)
            ok = abs(after - 1.0) < abs(before - 1.0)
            if ok:
                output[:, :, index] = corrected
        accepted[name] = ok
        ratios[name] = (before, after)

    report = {
        "changed": bool(np.any(output != frame)),
        "sigma": sigmas,
        "accepted": accepted,
        "ratio": ratios,
        "iterations": iterations,
        "method": "rl-blind",
        "time": time.perf_counter() - started,
    }
    return output, report
