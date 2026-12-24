"""Rebuild captures/<CLIP>/work from the raw video and the exports committed with the capture, without running
COLMAP again (which took 3 h 50 min for one clip). The work folder is what train_splat.py and prep_instance.py read.

Usage (repo root, in the environment of scripts/real/environment-gpu.yml: it needs OpenCV and pycolmap):
  rebuild_work.py CLIP VIDEO [--captures captures] [--skip-frames] [--allow-other-video] [--force]

CLIP     the capture's folder name under --captures; it must hold report.json, cameras.json and points3D.ply
VIDEO    the raw video the capture was made from (report.json records its name and its byte count)
--captures            the folder with the captures (default: captures)
--skip-frames         write the model only: the video is not decoded. The frames already in work/frames must be byte
                      for byte those of the last decode that passed (hashes in work/rebuild.json, check frames_verified;
                      otherwise nothing is written) and are checked against the poses and the points' colours (when
                      there are none, the model is written and the output says so)
--allow-other-video   accept a video with another byte count than the report recorded (a re-muxed or re-encoded
                      copy); the other checks then decide whether its frames are the capture's frames
--force               rebuild although work/ holds a real COLMAP model: work/sfm.json is renamed sfm.colmap.json,
                      work/sfm/sparse/<N> <N>.colmap, work/frames frames.colmap and work/sharpness.npy
                      sharpness.colmap.npy first; nothing is deleted. Without it such a folder is refused. A rebuilt
                      folder (work/sfm.json carries a "rebuilt" note) is rebuilt again without the flag.

Writes captures/<CLIP>/work/:
  sfm/sparse/<N>/cameras.txt, images.txt, points3D.txt   COLMAP text model: one camera, the registered images, the points
  frames/<index>.jpg    the registered frames, decoded from the video (JPEG quality 95); other files there stay
  sharpness.npy         the sharpness of every decoded frame
  sfm.json              report.json["sfm"] + registered_names + a "rebuilt" note; written only when no check failed,
                        and an earlier rebuilt one is removed when one failed, so that a failed folder cannot be trained on
  rebuild.json          the checks, what was not run, the selected frames that are not rebuilt, and the SHA-256 of
                        every frame (frames_sha256) when the decode passed decode and selection_reproduced

A rebuilt model has no 2D observations and no tracks: enough for train_splat.py and prep_instance.py, not for the
analyse and report stages of python -m cwar capture. Frames that were selected but not registered by COLMAP are not
in cameras.json and are not rebuilt; the output and rebuild.json say how many.

Checks (cwar.capture.rebuild explains each): video_bytes, decode, selection_reproduced, frames_match_poses,
frame_colours, model_reads_back; with --skip-frames frames_verified instead of decode and selection_reproduced, and
frames_present, which fails when only some of the registered frames are in work/frames. When the video's byte count
or the size of its first frame is wrong, or no hashes are recorded for frames_verified, nothing is written. Only
selection_reproduced sees frames that are one video frame off; frames_match_poses does not.
A decoder that returns the frames unrotated (landscape for a portrait capture) fails the decode check: the frames
are never turned here. frames_match_poses counts only the frames that tell their own pose from a neighbour's by more
than 2 grey levels: at least 8 must, and 90% of those must prefer their own pose.

Exit code: 0 every check passed; 1 a check failed (do not use the folder); 2 wrong use or refused (nothing written).
Decoding a two-minute 4K clip takes about 8 minutes. No GPU is needed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from cwar.capture.rebuild import RebuildRefused, rebuild  # noqa: E402

ap = argparse.ArgumentParser(description='Rebuild captures/CLIP/work from the video and the committed exports.')
ap.add_argument('clip'); ap.add_argument('video')
ap.add_argument('--captures', default='captures')
ap.add_argument('--skip-frames', action='store_true',
                help='write the model only; the frames already there must be those of the last decode that passed')
ap.add_argument('--allow-other-video', action='store_true', help='accept another byte count than the report recorded')
ap.add_argument('--force', action='store_true', help='move a real COLMAP model and its frames aside instead of refusing')
a = ap.parse_args()
work = Path(a.captures) / a.clip / 'work'
try:
    res = rebuild(Path(a.captures) / a.clip, a.video, force=a.force, skip_frames=a.skip_frames,
                  allow_other_video=a.allow_other_video, log=lambda s: print(s, flush=True))
except RebuildRefused as e:
    print(f'rebuild_work.py: refused: {e}', file=sys.stderr)
    sys.exit(2)
if res['failed']:
    where = f'see {work / "rebuild.json"}' if res['written'] else 'nothing was written'
    hint = ('give the raw video of this capture, or --allow-other-video for a copy of it' if res['failed'] == ['video_bytes']
            else 'the frames in work/frames are not those of a decode that passed; run again without --skip-frames'
            if res['failed'] == ['frames_verified']
            else 'do not train on this folder; fix what the failed line says and run again')
    print(f'REBUILD FAILED: {", ".join(res["failed"])} ({where}): {hint}', flush=True)
    sys.exit(1)
skipped = ''.join(f'; not run: {k} ({v})' for k, v in res['not_run'].items())
if res['usable']:
    print(f'REBUILD OK: {work} is ready for scripts/real/train_splat.py{skipped}', flush=True)
else:
    print(f'REBUILD OK, MODEL ONLY: {work} has no frames yet, run again without --skip-frames before training{skipped}', flush=True)
sys.exit(0)
