import numpy as np

from achrom.synthetic import make_dot_frame
from achrom.calibration import measure_displacements, calibrate
from achrom.correction import correct


def residual(frame, center):
    r, dr_red, dr_blue = measure_displacements(frame, center)
    return max(abs(dr_red).max(), abs(dr_blue).max())


def test_corrected_frame_channels_align():
    calib_frame, _ = make_dot_frame(k_red=0.04, k_blue=-0.03)
    coeffs_red, coeffs_blue = calibrate(calib_frame)

    test_frame, center2 = make_dot_frame(offset=75, step=50, k_red=0.04, k_blue=-0.03)

    assert residual(test_frame, center2) > 1.0
    fixed = correct(test_frame, center2, coeffs_red, coeffs_blue)
    assert residual(fixed, center2) < 0.3


def test_calibration_transfers_to_another_frame_size():
    calib_frame, _ = make_dot_frame(shape=(300, 300), k_red=0.04, k_blue=-0.03)
    coeffs_red, coeffs_blue = calibrate(calib_frame)

    test_frame, center = make_dot_frame(shape=(600, 600), k_red=0.04, k_blue=-0.03)
    fixed = correct(test_frame, center, coeffs_red, coeffs_blue)

    assert residual(fixed, center) < 0.3


def test_correction_uses_forward_radius_model():
    frame, center = make_dot_frame(
        shape=(1000, 1000), k_red=0.04, k_blue=-0.03,
    )
    coeffs_red, coeffs_blue = calibrate(frame)
    fixed = correct(frame, center, coeffs_red, coeffs_blue)

    assert residual(fixed, center) < 0.2
