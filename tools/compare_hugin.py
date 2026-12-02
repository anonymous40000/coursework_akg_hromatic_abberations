import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HUGIN = Path("/Applications/Hugin")
TCA = HUGIN / "Hugin.app/Contents/MacOS/tca_correct"
FULLA = HUGIN / "tools_mac/fulla"

FRAMES = {
    "detail_ca.jpg": "blue",
    "lens_ca.jpg": "blue",
    "tree2.jpg": "magenta",
    "tree.jpg": "magenta",
    "mytestcheck.png": "blue",
}


def fringe_count(image, kind):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    if kind == "blue":
        return int(((b - g >= 20) & (b - r >= 20)).sum())
    return int(((r - g >= 15) & (b - g >= 15)).sum())


def hugin_correct(path):
    image = cv2.imread(str(path))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name, index in (("red", 2), ("green", 1), ("blue", 0)):
            channel = image[:, :, index]
            cv2.imwrite(
                str(folder / f"{name}_{path.name}"),
                cv2.merge([channel, channel, channel]),
            )
        local = folder / path.name
        cv2.imwrite(str(local), image)
        result = subprocess.run(
            [
                str(TCA), "-m", "1",
                "-R", f"red_{path.name}",
                "-G", f"green_{path.name}",
                "-B", f"blue_{path.name}",
                path.name,
            ],
            cwd=folder, capture_output=True, text=True, check=True,
        )
        line = result.stdout.strip().splitlines()[-1]
        output = folder / "corrected.tif"
        subprocess.run(
            [str(FULLA), *line.split(), "--dont-rescale", f"--output={output}", path.name],
            cwd=folder, capture_output=True, text=True, check=True,
        )
        corrected = cv2.imread(str(output))
    return image, corrected, line


def main():
    sys.path.insert(0, str(ROOT))
    from achrom.compare import corner_residual
    from achrom.pipeline import process_frame

    for frame, kind in FRAMES.items():
        path = ROOT / "data" / frame
        before, hugin, line = hugin_correct(path)
        ours, _ = process_frame(before)
        print(
            f"{frame:17s} {kind:7s} "
            f"fringe {fringe_count(before, kind):7d} "
            f"-> ours {fringe_count(ours, kind):7d} "
            f"({100 * (1 - fringe_count(ours, kind) / max(fringe_count(before, kind), 1)):5.1f}%) "
            f"hugin {fringe_count(hugin, kind):7d} "
            f"({100 * (1 - fringe_count(hugin, kind) / max(fringe_count(before, kind), 1)):5.1f}%)  "
            f"shift {corner_residual(before):.2f}"
            f"->{corner_residual(ours):.2f}/"
            f"{corner_residual(hugin):.2f}"
        )
        print(f"    tca: {line}")


if __name__ == "__main__":
    main()
