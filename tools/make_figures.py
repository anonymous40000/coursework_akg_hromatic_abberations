import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs/explanatory_note/final/figures"

FRAMES = {
    "fig_lens.png": "data/lens_ca.jpg",
    "fig_tree2.png": "data/tree2.jpg",
    "fig_flower.png": "data/flower.jpeg",
    "fig_detail.png": "data/detail_ca.jpg",
}

TILE = 480
GAP = 8
SIDE = 360


def change_score(diff):
    return cv2.blur((diff > 2).astype(np.float32), (15, 15))


def crop_window(score, side):
    height, width = score.shape
    best = (-1.0, 0, 0)
    for y in range(0, height - side + 1, 16):
        for x in range(0, width - side + 1, 16):
            value = float(score[y:y + side, x:x + side].sum())
            if value > best[0]:
                best = (value, x, y)
    return best[1], best[2]


def tile(image, x, y, side):
    return cv2.resize(image[y:y + side, x:x + side], (TILE, TILE), interpolation=cv2.INTER_CUBIC)


def pick_window(fringe_only):
    density = change_score(fringe_only)
    for side in (SIDE, 256, 192, 128):
        side = min(side, *density.shape)
        x, y = crop_window(density, side)
        if float((fringe_only[y:y + side, x:x + side] > 2).mean()) >= 0.08:
            return x, y, side
    return x, y, side


def build(before, after, side, fringe_only):
    x, y, side = pick_window(fringe_only)
    canvas = np.full((TILE, 2 * TILE + GAP, 3), 255, np.uint8)
    canvas[:, :TILE] = tile(before, x, y, side)
    canvas[:, TILE + GAP:] = tile(after, x, y, side)
    return canvas, (x, y, side)


def main():
    sys.path.insert(0, str(ROOT))
    from achrom.pipeline import process_frame

    for name, rel in FRAMES.items():
        source = cv2.imread(str(ROOT / rel))
        if source is None:
            raise SystemExit(f"нет файла {rel}")
        after, report, stages = process_frame(
            source, enable_defringe=True, return_stages=True
        )
        side = min(SIDE, source.shape[0], source.shape[1])
        fringe_only = np.abs(
            stages["final"].astype(np.int16) - stages["geometry"].astype(np.int16)
        ).max(axis=2)
        canvas, window = build(source, after, side, fringe_only)
        cv2.imwrite(str(FIGURES / name), canvas)
        print(
            f"{name}: окно {window}, кайма "
            f"{report['defringe']['corrected_pixels']} px"
        )


if __name__ == "__main__":
    main()
