"""QuickTime / MP4 metadata without ffprobe.

Reads the atoms that matter for a capture: duration, the video track (codec, coded size, display
rotation, frame rate, colour transfer) and Apple's camera keys (make, model, lens, 35 mm-equivalent
focal length). GPS keys are replaced by a placeholder, so the result is safe to commit.
"""
from __future__ import annotations

import math
import struct
from collections import Counter
from pathlib import Path

_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf", b"meta", b"ilst", b"tref"}
_REDACTED = "(present, not recorded)"
# colr/nclx transfer characteristics (ITU-T H.273)
_TRANSFER = {1: "BT.709 (SDR)", 6: "BT.601 (SDR)", 13: "sRGB (SDR)", 16: "PQ (HDR10 / Dolby Vision)", 18: "HLG (HDR)"}


def _atoms(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        hs = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hs = 16
        elif size == 0:
            size = end - pos
        if size < hs:
            return
        yield typ, pos + hs, pos + size
        pos += size


def _times(f, body: int) -> tuple[int, int]:
    """(timescale, duration) of an mvhd/mdhd full box."""
    f.seek(body)
    version = f.read(1)[0]
    f.read(3)
    if version == 1:
        f.read(16)
        return struct.unpack(">IQ", f.read(12))
    f.read(8)
    return struct.unpack(">II", f.read(8))


def _decode_value(tp: int, raw: bytes):
    try:
        if tp == 1:
            return raw.decode("utf-8")
        if tp == 23 and len(raw) == 4:
            return round(struct.unpack(">f", raw)[0], 4)
        if tp == 24 and len(raw) == 8:
            return round(struct.unpack(">d", raw)[0], 6)
        if tp in (21, 22) and len(raw) in (1, 2, 4, 8):
            return int.from_bytes(raw, "big", signed=(tp == 21))
    except Exception:  # noqa: BLE001 - metadata is best effort
        pass
    return raw[:32].hex()


def read_metadata(path: str | Path) -> dict:
    path = Path(path)
    out: dict = {"file": path.name, "bytes": path.stat().st_size, "tracks": [], "apple": {}}

    def resolve(ctx: dict) -> None:
        """Item indices in an ilst refer to the keys atom of the same meta atom."""
        for idx, val in ctx["values"]:
            if 1 <= idx <= len(ctx["keys"]):
                k = ctx["keys"][idx - 1]
                out["apple"].setdefault(k, _REDACTED if "location" in k.lower() else val)

    with open(path, "rb") as f:
        total = f.seek(0, 2)
        ctx: dict = {"keys": [], "values": []}

        def walk(start: int, end: int, trak: dict | None = None) -> None:
            nonlocal ctx
            for typ, body, aend in _atoms(f, start, end):
                if typ == b"mvhd":
                    ts, dur = _times(f, body)
                    out["duration_s"] = round(dur / ts, 3) if ts else None
                elif typ == b"trak":
                    t: dict = {}
                    out["tracks"].append(t)
                    walk(body, aend, t)
                elif typ == b"tkhd" and trak is not None:
                    f.seek(body)
                    version = f.read(1)[0]
                    f.read(3)
                    f.read(20 if version == 0 else 32)  # times, track id, reserved, duration
                    f.read(16)  # reserved, layer, alternate group, volume, reserved
                    m = struct.unpack(">9i", f.read(36))
                    w, h = struct.unpack(">II", f.read(8))
                    a, b = m[0] / 65536, m[1] / 65536
                    trak["rotation_deg"] = int(round(math.degrees(math.atan2(b, a)))) % 360
                    trak["tkhd_wh"] = [round(w / 65536), round(h / 65536)]
                elif typ == b"mdhd" and trak is not None:
                    ts, dur = _times(f, body)
                    trak["timescale"] = ts
                    trak["duration_s"] = round(dur / ts, 3) if ts else None
                elif typ == b"hdlr":
                    f.seek(body + 8)
                    handler = f.read(4).decode("latin1")
                    if trak is not None and "handler" not in trak:
                        trak["handler"] = handler
                elif typ == b"stsd" and trak is not None:
                    f.seek(body + 12)
                    trak["codec"] = f.read(4).decode("latin1")
                    if trak.get("handler") == "vide":
                        f.seek(body + 40)
                        trak["coded_wh"] = list(struct.unpack(">HH", f.read(4)))
                        f.seek(body)
                        blob = f.read(min(aend - body, 8192))
                        boxes = [t.decode() for t in (b"hvcC", b"avcC", b"dvcC", b"dvvC", b"mdcv", b"clli") if t in blob]
                        trak["boxes"] = boxes
                        i = blob.find(b"colr")
                        if i >= 0 and blob[i + 4:i + 8] in (b"nclx", b"nclc"):
                            prim, transfer, matrix = struct.unpack(">HHH", blob[i + 8:i + 14])
                            trak["colour"] = {"primaries": prim, "transfer": transfer, "matrix": matrix,
                                              "transfer_name": _TRANSFER.get(transfer, f"code {transfer}")}
                elif typ == b"stts" and trak is not None:
                    f.seek(body + 4)
                    n = struct.unpack(">I", f.read(4))[0]
                    deltas: Counter = Counter()
                    count = 0
                    for _ in range(min(n, 200000)):
                        c, d = struct.unpack(">II", f.read(8))
                        count += c
                        deltas[d] += c
                    trak["samples"] = count
                    trak["sample_delta"] = deltas.most_common(1)[0][0] if deltas else None
                    trak["variable_frame_rate"] = len(deltas) > 1 and deltas.most_common(1)[0][1] < 0.95 * count
                elif typ == b"keys":
                    f.seek(body + 4)
                    n = struct.unpack(">I", f.read(4))[0]
                    for _ in range(n):
                        ks, _ns = struct.unpack(">I4s", f.read(8))
                        ctx["keys"].append(f.read(ks - 8).decode("utf-8", "replace"))
                elif typ == b"ilst":
                    for t2, b2, e2 in _atoms(f, body, aend):
                        for t3, b3, e3 in _atoms(f, b2, e2):
                            if t3 == b"data":
                                f.seek(b3)
                                tp = struct.unpack(">I", f.read(4))[0]
                                f.read(4)
                                raw = f.read(min(e3 - b3 - 8, 512))
                                ctx["values"].append((struct.unpack(">I", t2)[0], _decode_value(tp, raw)))
                elif typ in (b"\xa9mak", b"\xa9mod", b"\xa9swr", b"\xa9day"):
                    f.seek(body)
                    raw = f.read(min(aend - body, 200))
                    out["apple"].setdefault(typ.decode("latin1"), raw[4:].decode("utf-8", "replace"))
                elif typ == b"\xa9xyz":
                    out["apple"]["\xa9xyz"] = _REDACTED
                elif typ in _CONTAINERS:
                    if typ == b"meta":
                        f.seek(body)
                        peek = f.read(8)
                        outer, ctx = ctx, {"keys": [], "values": []}
                        walk(body + 4 if peek[4:8] != b"hdlr" else body, aend, trak)
                        resolve(ctx)
                        ctx = outer
                    else:
                        walk(body, aend, trak)

        walk(0, total)

    video = next((t for t in out["tracks"] if t.get("handler") == "vide"), None)
    out["has_audio"] = any(t.get("handler") == "soun" for t in out["tracks"])
    if video:
        rot = video.get("rotation_deg", 0)
        w, h = video.get("coded_wh") or video.get("tkhd_wh") or [0, 0]
        out["video"] = {
            "codec": video.get("codec"),
            "coded_wh": [w, h],
            "rotation_deg": rot,
            "display_wh": [h, w] if rot in (90, 270) else [w, h],
            "fps": round(video["timescale"] / video["sample_delta"], 3) if video.get("sample_delta") else None,
            "frames": video.get("samples"),
            "variable_frame_rate": video.get("variable_frame_rate"),
            "transfer": (video.get("colour") or {}).get("transfer_name"),
            "dolby_vision": any(b in (video.get("boxes") or []) for b in ("dvcC", "dvvC")),
        }
    a = out["apple"]
    out["device"] = {
        "make": a.get("com.apple.quicktime.make") or a.get("\xa9mak"),
        "model": a.get("com.apple.quicktime.model") or a.get("\xa9mod"),
        "software": a.get("com.apple.quicktime.software") or a.get("\xa9swr"),
        "created": a.get("com.apple.quicktime.creationdate") or a.get("\xa9day"),
        "lens": a.get("com.apple.quicktime.camera.lens_model"),
        "focal_35mm_equiv": a.get("com.apple.quicktime.camera.focal_length.35mm_equivalent"),
    }
    return out


def focal_px_from_35mm(focal_35mm: float, width: int, height: int) -> float:
    """Focal length in pixels implied by a 35 mm-equivalent focal length (diagonal convention)."""
    return float(focal_35mm) * math.hypot(width, height) / math.hypot(36.0, 24.0)
