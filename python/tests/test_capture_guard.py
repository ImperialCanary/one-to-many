"""`cwar capture` refuses to analyse, report or map again a work folder that scripts/real/rebuild_work.py rebuilt from
the committed exports (cwar.capture.process.refuse_rebuilt): such a model has no 2D observations or tracks, and the
stages would write the exports again from it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cwar.capture.process import RebuiltWorkFolder, process_joint, process_video, rebuilt_note, refuse_rebuilt
from cwar.capture.rebuild import REBUILT_KEY


def capture_folder(root: Path, rebuilt: bool) -> Path:
    """A capture folder with its exports and a work/sfm.json, rebuilt (with the note) or from a real COLMAP run."""
    (root / "work" / "frames").mkdir(parents=True)
    sfm = {"images": 3, "models": [{"id": 0, "registered": 3}], "registered_names": ["00001.jpg", "00002.jpg", "00003.jpg"]}
    if rebuilt:
        sfm[REBUILT_KEY] = {"from": "cameras.json, points3D.ply, report.json", "video": "IMG_X.MOV"}
    (root / "work" / "sfm.json").write_text(json.dumps(sfm), encoding="utf-8")
    for name, data in (("cameras.json", b'{"cameras": []}'), ("points3D.ply", b"ply\nend_header\n"),
                       ("report.json", b'{"sfm": {}}'), ("report.md", b"# IMG_X\n"), ("contact.jpg", b"\xff\xd8"),
                       ("work/frames/00001.jpg", b"\xff\xd8 frame")):
        (root / name).write_bytes(data)
    return root


def snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("stages", [("analyse",), ("report",), ("analyse", "report"), ("sfm",), ("sfm", "report"),
                                    ("frames",), ("meta", "analyse", "report")])
def test_stages_that_would_write_the_exports_from_a_rebuilt_model_are_refused(tmp_path, stages):
    root = capture_folder(tmp_path / "caps" / "IMG_X", rebuilt=True)
    before = snapshot(tmp_path)
    with pytest.raises(RebuiltWorkFolder) as e:
        process_video(tmp_path / "IMG_X.MOV", tmp_path / "caps", stages=stages)
    assert "rebuild_work.py" in str(e.value) and "Nothing was written" in str(e.value)
    assert all(s in str(e.value) for s in stages if s != "meta")
    assert snapshot(tmp_path) == before  # not even work/meta.json: the check comes first
    assert rebuilt_note(root) == {"from": "cameras.json, points3D.ply, report.json", "video": "IMG_X.MOV"}


def test_a_new_run_from_the_video_and_a_real_model_pass(tmp_path):
    rebuilt = capture_folder(tmp_path / "a", rebuilt=True)
    real = capture_folder(tmp_path / "b", rebuilt=False)
    refuse_rebuilt(rebuilt, ("meta", "frames", "sfm", "report"))  # decodes and maps again: a real model replaces it
    refuse_rebuilt(rebuilt, ("frames", "sfm"))
    refuse_rebuilt(rebuilt, ("meta",))
    refuse_rebuilt(real, ("analyse", "report"))
    refuse_rebuilt(tmp_path / "nothing-yet", ("analyse", "report"))  # no work folder at all
    assert rebuilt_note(real) is None and rebuilt_note(tmp_path / "nothing-yet") is None


def test_a_joint_placement_refuses_a_rebuilt_clip_before_writing(tmp_path):
    a = capture_folder(tmp_path / "caps" / "IMG_A", rebuilt=False)
    b = capture_folder(tmp_path / "caps" / "IMG_B", rebuilt=True)
    before = snapshot(tmp_path)
    with pytest.raises(RebuiltWorkFolder) as e:
        process_joint("joint", [a, b], tmp_path / "caps")
    assert "IMG_B" in str(e.value) and "IMG_A" not in str(e.value)
    assert snapshot(tmp_path) == before and not (tmp_path / "caps" / "joint").exists()


def test_the_command_line_refuses_in_one_line_and_writes_nothing(tmp_path, capsys):
    from cwar.cli import main

    capture_folder(tmp_path / "caps" / "IMG_X", rebuilt=False)
    capture_folder(tmp_path / "caps" / "IMG_Y", rebuilt=True)
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit) as e:  # the second video is refused before the first is analysed
        main(["capture", str(tmp_path / "IMG_X.MOV"), str(tmp_path / "IMG_Y.MOV"), "--out", str(tmp_path / "caps"),
              "--stages", "analyse,report"])
    msg = str(e.value.code)
    assert msg.startswith("capture: ") and "IMG_Y" in msg and "\n" not in msg
    assert snapshot(tmp_path) == before
