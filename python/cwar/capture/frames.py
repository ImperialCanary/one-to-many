"""Decode a capture video once: per-frame quality metrics, the sharpest frame per window, thumbnails.

Sharpness is the variance of the Laplacian on a grey copy resized so its short side is 540 px, so the
numbers are comparable between 1080p and 4K clips. Frames are saved under their source frame index
(`00123.jpg` is frame 123, at 123 / fps seconds), so every later stage can recover the time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SHARP_SHORT_SIDE = 540
BLUR_THRESHOLD = 30.0  # smoothed sharpness below this is visibly smeared at 1080p (checked on IMG_1783)


def _cv2():
    import cv2

    return cv2


def scan_video(video: str | Path, work: str | Path, window_s: float = 0.5, jpeg_quality: int = 95,
               thumb_height: int = 480) -> dict:
    """Write `work/frames/*.jpg` (sharpest frame per `window_s`) and `work/metrics.json`; return a summary."""
    cv2 = _cv2()
    work = Path(work)
    frames_dir = work / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = max(1, int(round(window_s * fps)))

    rows: list[dict] = []
    selected: list[int] = []
    thumbs: dict[int, np.ndarray] = {}
    best: tuple[float, int, np.ndarray] | None = None
    shape = None

    def flush() -> None:
        nonlocal best
        if best is None:
            return
        _s, idx, fr = best
        cv2.imwrite(str(frames_dir / f"{idx:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        h, w = fr.shape[:2]
        thumbs[idx] = cv2.resize(fr, (max(1, round(w * thumb_height / h)), thumb_height), interpolation=cv2.INTER_AREA)
        selected.append(idx)
        best = None

    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        shape = fr.shape
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        s = SHARP_SHORT_SIDE / min(g.shape)
        small = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else g
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
        rows.append({"i": i, "t": round(i / fps, 3), "sharp": round(sharp, 1), "mean": round(float(g.mean()), 1),
                     "clip_hi": round(float((g >= 250).mean() * 100), 2), "clip_lo": round(float((g <= 5).mean() * 100), 2)})
        if best is None or sharp > best[0]:
            best = (sharp, i, fr)
        if (i + 1) % win == 0:
            flush()
        i += 1
    flush()
    cap.release()
    if not rows:
        raise RuntimeError(f"no frames decoded from {video}")

    (work / "metrics.json").write_text(json.dumps({"fps": fps, "window": win, "selected": selected, "frames": rows}))
    _write_sheets(work, thumbs, rows, fps)

    sharp = np.array([r["sharp"] for r in rows])
    mean = np.array([r["mean"] for r in rows])
    clip = np.array([r["clip_hi"] for r in rows])
    sel_sharp = np.array([rows[k]["sharp"] for k in selected])
    return {
        "fps": round(float(fps), 3),
        "decoded_frames": len(rows),
        "frame_wh": [int(shape[1]), int(shape[0])] if shape is not None else None,
        "window_frames": win,
        "selected_frames": len(selected),
        "sharpness": {"median": round(float(np.median(sharp)), 1), "p10": round(float(np.percentile(sharp, 10)), 1),
                      "p90": round(float(np.percentile(sharp, 90)), 1),
                      "selected_median": round(float(np.median(sel_sharp)), 1),
                      "selected_below_threshold": int((sel_sharp < BLUR_THRESHOLD).sum())},
        "blurry_runs": blurry_runs(sharp, fps),
        "brightness": {"median": round(float(np.median(mean)), 1), "min": round(float(mean.min()), 1),
                       "max": round(float(mean.max()), 1), "range_over_median": round(float(np.ptp(mean) / max(np.median(mean), 1e-6)), 2)},
        "clipped_highlights_pct": {"median": round(float(np.median(clip)), 2), "max": round(float(clip.max()), 2)},
    }


def blurry_runs(sharp: np.ndarray, fps: float, threshold: float = BLUR_THRESHOLD, min_s: float = 0.2) -> list[dict]:
    """Stretches where 5-frame-smoothed sharpness stays under `threshold` for at least `min_s` seconds."""
    sm = np.convolve(sharp, np.ones(5) / 5, mode="same")
    runs, start = [], None
    for i, v in enumerate(sm):
        if v < threshold and start is None:
            start = i
        if (v >= threshold or i == len(sm) - 1) and start is not None:
            if (i - start) / fps >= min_s:
                runs.append({"start_s": round(start / fps, 1), "end_s": round(i / fps, 1), "min": round(float(sm[start:i + 1].min()), 1)})
            start = None
    return runs


def _write_sheets(work: Path, thumbs: dict[int, np.ndarray], rows: list[dict], fps: float) -> None:
    """`contact.jpg`: 24 evenly spaced selected frames. `sheets/`: one selected frame per second, 8 per sheet."""
    cv2 = _cv2()
    idx = sorted(thumbs)
    if not idx:
        return

    def label(img: np.ndarray, k: int, scale: float) -> np.ndarray:
        img = img.copy()
        cv2.putText(img, f"{k / fps:.1f}s", (6, int(26 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 255, 255), 2)
        cv2.putText(img, f"sharp {rows[k]['sharp']:.0f}", (6, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 255, 255), 2)
        return img

    def grid(imgs: list[np.ndarray], cols: int) -> np.ndarray:
        H = max(t.shape[0] for t in imgs)
        W = max(t.shape[1] for t in imgs)
        pad = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in imgs]
        while len(pad) % cols:
            pad.append(np.zeros_like(pad[0]))
        return np.vstack([np.hstack(pad[r:r + cols]) for r in range(0, len(pad), cols)])

    pick = [idx[int(round(j))] for j in np.linspace(0, len(idx) - 1, min(24, len(idx)))]
    small = [cv2.resize(thumbs[k], (round(thumbs[k].shape[1] * 0.5), round(thumbs[k].shape[0] * 0.5))) for k in pick]
    cv2.imwrite(str(work / "contact.jpg"), grid([label(s, k, 0.6) for s, k in zip(small, pick)], 8), [cv2.IMWRITE_JPEG_QUALITY, 88])

    sheets = work / "sheets"
    sheets.mkdir(exist_ok=True)
    for old in sheets.glob("*.jpg"):
        old.unlink()
    per_sec: dict[int, int] = {}
    for k in idx:  # the selected frame nearest each whole second
        sec = int(round(k / fps))
        if sec not in per_sec or abs(k / fps - sec) < abs(per_sec[sec] / fps - sec):
            per_sec[sec] = k
    secs = sorted(per_sec)
    for s0 in range(0, len(secs), 8):
        grp = secs[s0:s0 + 8]
        img = grid([label(thumbs[per_sec[s]], per_sec[s], 1.0) for s in grp], 4)
        cv2.imwrite(str(sheets / f"sheet_{grp[0]:03d}-{grp[-1]:03d}s.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
