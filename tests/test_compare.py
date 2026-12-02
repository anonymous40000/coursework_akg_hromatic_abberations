import cv2
import numpy as np

from achrom.compare import (
    apply_ca_remap,
    compare,
    corner_residual,
    correct_global_shift,
    opencv_baseline,
)
from achrom.synthetic import make_texture_frame


def test_global_shift_baseline_removes_pure_translation():
    gray = make_texture_frame((256, 256), seed=6)
    matrix = np.float32([[1, 0, 4], [0, 1, -3]])
    blue = cv2.warpAffine(
        gray, matrix, (256, 256), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    frame = cv2.merge([blue, gray.copy(), gray.copy()])

    fixed = correct_global_shift(frame)

    assert corner_residual(frame) > 2.0
    assert corner_residual(fixed) < 0.5


def test_ca_comparison_beats_global_shift_baseline():
    gray = make_texture_frame((384, 384), seed=4)
    frame = cv2.merge([gray.copy(), gray.copy(), gray.copy()])

    result = compare(frame, k_blue=0.03, k_red=-0.02)

    assert result["before"] > 0.8
    assert result["ours"] < 0.5 * result["before"]
    assert result["ours"] < result["baseline"]


def test_independent_generator_is_not_the_fitted_model():
    gray = make_texture_frame((384, 384), seed=4)
    frame = cv2.merge([gray.copy(), gray.copy(), gray.copy()])

    distorted = apply_ca_remap(frame, 0.03, -0.02)

    assert np.array_equal(distorted[:, :, 1], frame[:, :, 1])
    assert not np.array_equal(distorted[:, :, 0], frame[:, :, 0])
    assert corner_residual(distorted) > 0.8


def test_opencv_radial_baseline_reduces_independent_field():
    gray = make_texture_frame((384, 384), seed=4)
    frame = cv2.merge([gray.copy(), gray.copy(), gray.copy()])
    corrupted = apply_ca_remap(frame, 0.02, -0.012)

    fixed = opencv_baseline(corrupted)

    assert corner_residual(corrupted) > 0.4
    assert corner_residual(fixed) < 0.5 * corner_residual(corrupted)
