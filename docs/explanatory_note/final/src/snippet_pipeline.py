# pipeline.py: порядок стадий конвейера (фрагмент)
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
