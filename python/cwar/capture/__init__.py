"""Capture checks: from a phone video of an object to selected frames, a COLMAP model and a report.

``python -m cwar capture VIDEO... --out captures`` runs, per video:

1. ``mov``     container metadata (device, lens, frame rate, rotation, SDR/HDR), GPS redacted;
2. ``frames``  per-frame sharpness, brightness and clipping, and the sharpest frame per half second;
3. ``sfm``     COLMAP (pycolmap) on those frames, then coverage around the object: rings, elevation,
               pitch, azimuth gaps, unregistered stretches, frames placed under the table, collapsed
               (degenerate) models, support plane, rough extents, ruler candidates;
4. ``process`` ``report.md`` / ``report.json``, ``contact.jpg``, ``coverage.png``, ``cameras.json``,
               ``points3D.ply``; a ``review.md`` next to the report is included in it.

``--joint NAME`` places step videos (or extra passes) in the frame of the clip that goes around the
object: the clips are matched against each other and each clip's own model is mapped onto the
reference's through the 3D points they share (``align``). ``--focal`` fixes the focal length, e.g.
to a scan's value for a step video filmed with the same phone and zoom. Needs
``pip install -e .[capture]`` (OpenCV and pycolmap).
"""
