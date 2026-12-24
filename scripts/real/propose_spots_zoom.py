"""The zoom tool of a spot-proposal folder (scripts/real/propose_spots.py prepare copies this file into the folder
as zoom.py, beside the photos).

Usage:  python zoom.py PHOTO X0 Y0 X1 Y1 [--mark X,Y]

PHOTO is a photo id of the folder (p01, p02, ...). The rectangle is given in the pixel coordinates of the photo's
ruler. The tool cuts it out of the photo without marks (PHOTO/clean.png), enlarges it up to 4 times, draws a ruler
in the SAME coordinates on a white border, with finer ticks, and saves it beside the photo as
PHOTO/zoom_X0_Y0_X1_Y1.png. --mark X,Y draws a thin cross with an open centre at that point, to check that a
pair of coordinates lies where it was meant to (the file name then ends _mark_X_Y).

It reads and writes only inside its own folder. Standard library and PIL only."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAD = 70          # the white border of the ruler, along the top and the left
EDGE = 44         # white along the right and the bottom, so that the last numbers of the ruler are whole
LONG_SIDE = 1200  # an enlarged cut is about this long on its longer side
MAX_SCALE = 4.0
MIN_SIDE = 20     # a rectangle smaller than this shows nothing
FONTS = ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc", "DejaVuSans-Bold.ttf")


def font(size: int):
    """A plain bold font of that size; PIL's own when the system has none of the usual ones."""
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def tick_step(span: float) -> int:
    """The distance between two ruler ticks, in photo pixels, for a cut that spans this many."""
    return 10 if span <= 150 else 20 if span <= 300 else 50 if span <= 700 else 100


def zoom(clean: Image.Image, box: tuple[int, int, int, int], mark: tuple[float, float] | None = None
         ) -> tuple[Image.Image, tuple[int, int, int, int], float, int]:
    """The enlarged cut of ``box`` (x0, y0, x1, y1 in photo pixels) with its ruler.

    Returns (picture, the box after clipping to the photo, the enlargement, the tick distance). A photo pixel
    x is drawn from PAD + (x - x0) * scale on, and the tick of a number sits on the left (upper) edge of that
    pixel, as on the photo's own ruler. Raises ValueError when the clipped box is too small."""
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(clean.width, int(box[2])), min(clean.height, int(box[3]))
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        raise ValueError(f"the rectangle is smaller than {MIN_SIDE} px or outside the photo, which is {clean.width} x "
                         f"{clean.height}: give X0 Y0 X1 Y1 inside it, in the ruler's coordinates")
    cut = clean.crop((x0, y0, x1, y1))
    s = max(1.0, min(MAX_SCALE, LONG_SIDE / max(cut.size)))
    big = cut.resize((round(cut.width * s), round(cut.height * s)), Image.LANCZOS)
    out = Image.new("RGB", (big.width + PAD + EDGE, big.height + PAD + EDGE), "white")
    out.paste(big, (PAD, PAD))
    d = ImageDraw.Draw(out)
    f = font(24)
    step = tick_step(max(x1 - x0, y1 - y0))
    for x in range(-(-x0 // step) * step, x1, step):
        px = PAD + (x - x0) * s
        d.line([(px, PAD - 14), (px, PAD)], fill="black", width=3)
        d.text((px - 22, 8), str(x), fill="black", font=f)
    for y in range(-(-y0 // step) * step, y1, step):
        py = PAD + (y - y0) * s
        d.line([(PAD - 14, py), (PAD, py)], fill="black", width=3)
        d.text((2, py - 13), str(y), fill="black", font=f)
    if mark is not None and x0 <= mark[0] < x1 and y0 <= mark[1] < y1:
        mx, my = PAD + (mark[0] + 0.5 - x0) * s, PAD + (mark[1] + 0.5 - y0) * s  # the centre of that pixel
        for a, b in ((8, 40), (-8, -40)):  # four arms that leave the point itself uncovered
            for col, w in (((0, 0, 0), 5), ((255, 0, 255), 2)):
                d.line([(mx + a, my), (mx + b, my)], fill=col, width=w)
                d.line([(mx, my + a), (mx, my + b)], fill=col, width=w)
    return out, (x0, y0, x1, y1), s, step


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Enlarge a rectangle of a photo, with a ruler in the photo's coordinates.")
    ap.add_argument("photo", help="photo id: the name of the photo's folder (p01, p02, ...)")
    ap.add_argument("box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--mark", default=None, metavar="X,Y", help="draw a cross at this point of the photo")
    a = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    folder = here / a.photo
    if Path(a.photo).name != a.photo or not (folder / "clean.png").is_file():
        ids = ", ".join(sorted(p.name for p in here.iterdir() if (p / "clean.png").is_file()))
        print(f'zoom: no photo "{a.photo}" in this folder: the photos are {ids}', file=sys.stderr)
        return 2
    if not all(math.isfinite(v) for v in a.box):
        print(f"zoom: X0 Y0 X1 Y1 must be numbers of the photo's ruler, found {' '.join(f'{v:g}' for v in a.box)}", file=sys.stderr)
        return 2
    mark = None
    if a.mark is not None:
        try:
            mark = tuple(float(t) for t in a.mark.split(","))
            assert len(mark) == 2 and all(math.isfinite(v) for v in mark)
        except (ValueError, AssertionError):
            print(f"zoom: --mark takes X,Y (two numbers with a comma, no space), found {a.mark!r}", file=sys.stderr)
            return 2
    with Image.open(folder / "clean.png") as im:
        try:
            out, (x0, y0, x1, y1), s, step = zoom(im.convert("RGB"), tuple(a.box), mark)
        except ValueError as e:
            print(f"zoom: {e}", file=sys.stderr)
            return 2
    name = f"zoom_{x0}_{y0}_{x1}_{y1}" + (f"_mark_{int(mark[0])}_{int(mark[1])}" if mark else "") + ".png"
    out.save(folder / name)
    shown = mark is None or (x0 <= mark[0] < x1 and y0 <= mark[1] < y1)
    print(f"saved {(folder / name).as_posix()} | shows x {x0}..{x1}, y {y0}..{y1} at {s:.1f}x; ruler ticks every {step} px "
          "in the photo's own coordinates" + ("" if mark is None else f"; cross at ({mark[0]:g}, {mark[1]:g})" if shown
                                                else f"; the point ({mark[0]:g}, {mark[1]:g}) is outside this rectangle"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
