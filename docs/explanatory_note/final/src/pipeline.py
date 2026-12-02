from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np

from .auto import correct_auto, residual
from .axial import correct_axial
from .correction import correct
from .defringe import defringe

def process_frame(
    frame_bgr: np.ndarray,
    enable_defringe: bool = True,
    return_stages: bool = False,
    enable_axial: bool = False,
    calibration=None,
):
    started = time.perf_counter()
    if not isinstance(frame_bgr, np.ndarray):
        raise TypeError("Ожидается изображение numpy.ndarray")
    if frame_bgr.dtype != np.uint8:
        raise TypeError("Изображение должно иметь тип uint8")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Ожидается цветное изображение BGR с тремя каналами")

    source = frame_bgr.copy()
    before_geometry = residual(source)
    prealigned = source
    if calibration:
        center = (frame_bgr.shape[1] / 2.0, frame_bgr.shape[0] / 2.0)
        prealigned = correct(
            source, center, calibration["r"], calibration["b"]
        )
    geometry_image, geometry_report = correct_auto(prealigned)
    after_geometry = residual(geometry_image)

    working = geometry_image
    axial_report = None
    if enable_axial:
        working, axial_report = correct_axial(geometry_image)

    if enable_defringe:
        final_image, fringe_report = defringe(working)
    else:
        final_image = working.copy()
        fringe_report = {
            "changed": 0.0,
            "zone": 0.0,
            "candidate_pixels": 0,
            "corrected_pixels": 0,
            "changed_by_channel": {"b": 0, "g": 0, "r": 0},
            "mean_abs_delta": {"b": 0.0, "g": 0.0, "r": 0.0},
            "time": 0.0,
            "method": "disabled",
        }

    geometry_report_for_output = {
        key: value for key, value in geometry_report.items() if key != "models"
    }
    changed = np.any(final_image != source, axis=2)
    report: Dict[str, object] = {
        "axial": axial_report,
        "geometry": geometry_report_for_output,
        "residual_before_geometry": before_geometry,
        "residual_after_geometry": after_geometry,
        "defringe": fringe_report,
        "changed_fraction_total": float(changed.mean()),
        "applied": bool(
            geometry_report["applied"]
            or fringe_report["corrected_pixels"]
            or (axial_report and axial_report["changed"])
        ),
        "elapsed_seconds": 0.0,
    }
    report["elapsed_seconds"] = time.perf_counter() - started

    if return_stages:
        stages = {
            "source": source,
            "geometry": geometry_image,
            "final": final_image,
        }
        if axial_report is not None:
            stages["axial"] = working
        return final_image, report, stages
    return final_image, report
