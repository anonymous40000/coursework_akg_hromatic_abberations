import cv2
import numpy as np

from achrom.axial import correct_axial, estimate_sigma
from achrom.synthetic import make_texture_frame


def _sharpness(channel):
    return float(cv2.Laplacian(channel.astype(np.float32), cv2.CV_32F).var())


def _defocused_frame(sigma_r, sigma_b):
    gray = make_texture_frame(shape=(192, 192), seed=3)
    red = cv2.GaussianBlur(gray, (0, 0), sigma_r)
    blue = cv2.GaussianBlur(gray, (0, 0), sigma_b)
    return cv2.merge([blue, gray.copy(), red]), gray


def test_estimate_sigma_recovers_known_defocus():
    frame, gray = _defocused_frame(1.2, 0.6)

    assert abs(estimate_sigma(frame[:, :, 2], gray) - 1.2) < 0.2
    assert abs(estimate_sigma(frame[:, :, 0], gray) - 0.6) < 0.2


def test_correct_axial_restores_sharpness_of_blurred_channels():
    frame, gray = _defocused_frame(1.2, 1.0)
    flat = gray.astype(np.float32).ravel()
    before_red = np.corrcoef(frame[:, :, 2].astype(np.float32).ravel(), flat)[0, 1]
    before_blue = np.corrcoef(frame[:, :, 0].astype(np.float32).ravel(), flat)[0, 1]

    fixed, report = correct_axial(frame)

    assert report["changed"] is True
    for index, before in ((2, before_red), (0, before_blue)):
        after = np.corrcoef(fixed[:, :, index].astype(np.float32).ravel(), flat)[0, 1]
        assert after > before
        assert after > 0.9


def test_correct_axial_leaves_sharp_frame_untouched():
    gray = make_texture_frame(shape=(192, 192), seed=5)
    frame = cv2.merge([gray.copy(), gray.copy(), gray.copy()])

    fixed, report = correct_axial(frame)

    assert report["changed"] is False
    assert np.array_equal(fixed, frame)


def test_pipeline_axial_stage_is_opt_in():
    from achrom.pipeline import process_frame

    frame, _ = _defocused_frame(1.5, 1.0)

    _, off = process_frame(frame, enable_axial=False)
    _, on = process_frame(frame, enable_axial=True)

    assert off["axial"] is None
    assert on["axial"]["changed"] is True


def test_estimate_sigma_keeps_native_resolution_on_large_frames():
    from achrom.axial import estimate_sigma

    texture = make_texture_frame((768, 2048), seed=5)
    red = cv2.GaussianBlur(texture, (0, 0), 1.2)
    blue = cv2.GaussianBlur(texture, (0, 0), 0.6)

    assert abs(estimate_sigma(red, texture) - 1.2) < 0.15
    assert abs(estimate_sigma(blue, texture) - 0.6) < 0.15


def test_correct_axial_rejects_oversharpening():
    gray = make_texture_frame(shape=(192, 192), seed=9)
    blue = cv2.GaussianBlur(gray, (0, 0), 0.8)
    rng = np.random.default_rng(0)
    blue = np.clip(
        blue.astype(np.int16) + rng.integers(-25, 26, blue.shape), 0, 255
    ).astype(np.uint8)
    frame = cv2.merge([blue, gray.copy(), gray.copy()])

    fixed, report = correct_axial(frame)

    assert report["sigma"]["b"] >= 0.2
    assert report["accepted"]["b"] is False
    assert np.array_equal(fixed[:, :, 0], frame[:, :, 0])
    before, after = report["ratio"]["b"]
    assert after > before
