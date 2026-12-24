"""Write the clicks file of a task with more steps from the clicks of a task on the same parts, without new clicks.

The right spot of a step is a point of its part (the task's rule: the centre of a button, the middle of the
portafilter handle), so a step that is new but on a part that already has a spot can take that spot: "Remove the
portafilter" the spot of "Lock the portafilter in", "Turn off the power" that of "Turn on the power". This is how the
ten-step task scripts/real/task_espresso_script.json gets its clicks from those of the seven-step task_espresso.json.

Usage (repo root):
  extend_task.py CLICKS --task FILE --out FILE [--overwrite]

CLICKS       a clicks file (cw-clicks) of the old task, as the click page downloads it; it is only read
--task       the task file (cw-task) of the new task; it must have another id than the task of CLICKS
--out        the clicks file to write for the new task: the only file this writes
--overwrite  replace --out when it exists and is a clicks file of the new task for the same machine (an earlier
             output of this script); nothing else is ever replaced

In the file written, every step of the new task has the spot of the step of the old task that is on the same part:
the photo, the pixel, the second photo that checks it, and its note. The part clicks, the hidden marks, the notes,
the instance, the model and the frame size are carried over as they are, and a line is added to the notes that
says which old step each new step took its spot from (the step numbers in the old notes are the old task's).

It stops, with one line that says what to do and exit code 2, when
  - a step of the new task is on a part that has no spot in CLICKS,
  - two steps of the old task on one part that the new task uses have different spots (it cannot choose),
  - --out is CLICKS or the task file, or exists and --overwrite is not given,
  - --out exists and is anything but a clicks file of the new task for the same machine, even with --overwrite
    (a mistyped --out must not cost the clicks of another machine or of the old task, or a task file),
  - --out cannot be written,
  - the new task has the id of the old one (the click page keeps its autosaved clicks under the task's id),
  - CLICKS or the task file cannot be used, or the clicks would not fit the new task.

Then annotate a copy of the instance with the new file. The part clicks are the same, so the part labels can stay:
  annotate_instance.py INSTANCE --clicks OUT --task FILE --stages spots,object,guidance"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from cwar.capture.annotate import CLICKS_FORMAT, AnnotationError, load_task, validate_clicks  # noqa: E402


class Refusal(ValueError):
    """The clicks cannot be carried to the new task; the message is one line that says what to do."""


def same_file(a: Path, b: Path) -> bool:
    """Whether two paths name one file, however they are spelled (another case on Windows, a link)."""
    if a.exists() and b.exists():
        return os.path.samefile(a, b)
    return a.resolve() == b.resolve()


def replaceable(out: Path, new: dict) -> bool:
    """Whether the file at ``out`` is a clicks file of the task and the machine of ``new``: what an earlier run of
    this script wrote there, and the only thing --overwrite replaces. Clicks are hand work that git does not keep."""
    try:
        old = json.loads(out.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (isinstance(old, dict) and old.get('format') == CLICKS_FORMAT and old.get('task') == new['task']
            and old.get('instance') == new.get('instance'))


def describe(spot: dict) -> str:
    """A spot as a person reads it on the click page: the photo and pixel of its click and of its second photo."""
    chk = spot.get('check')
    return (f"{spot.get('frame')} {spot.get('px')}"
            + (f", second photo {chk.get('frame')} {chk.get('px')}" if isinstance(chk, dict) else ', no second photo')
            + (f", note {spot['note']!r}" if spot.get('note') else ''))


def extend_clicks(clicks: dict, task: dict, source: str = 'the clicks file') -> dict:
    """The clicks of ``task`` made from ``clicks`` of another task: each step gets the spot of the old step on the
    same part; everything else is carried over. ``source`` names the old file in the messages and in the notes.
    Steps are numbered from 1 in the messages and the notes, as on the click page; the file counts them from 0.
    Raises Refusal."""
    if not isinstance(clicks, dict) or clicks.get('format') != CLICKS_FORMAT or clicks.get('version') != 1:
        raise Refusal(f'{source} is not a clicks file ("format": "{CLICKS_FORMAT}", "version": 1): pass the file the '
                      'click page downloaded')
    if clicks.get('task') == task['id']:
        raise Refusal(f'the new task has the id of the task the clicks were made for ("{task["id"]}"): give the new '
                      'task file its own "id", so that the old task and its clicks stay as they are')
    spots = clicks.get('spots')
    if not isinstance(spots, list) or not all(
            isinstance(s, dict) and isinstance(s.get('step'), int) and isinstance(s.get('part'), str) for s in spots):
        raise Refusal(f'{source}: "spots" must be a list of spots, each with its "step" and "part": pass the file the '
                      'click page downloaded')
    by_part: dict[str, list[dict]] = {}
    for s in sorted(spots, key=lambda s: s['step']):
        by_part.setdefault(s['part'], []).append(s)
    used = list(dict.fromkeys(st['part'] for st in task['steps']))
    for part in used:
        first = by_part.get(part, [None])[0]
        for other in by_part.get(part, [])[1:]:
            if {k: v for k, v in other.items() if k != 'step'} != {k: v for k, v in first.items() if k != 'step'}:
                raise Refusal(f'steps {first["step"] + 1} and {other["step"] + 1} of {source} are both on part "{part}" '
                              f'but have different spots ({describe(first)}; {describe(other)}): give them the same '
                              'spot, or remove one, so that the new steps on that part know which to take')
    missing = [f'step {k + 1} ("{st["text"]}", {st["part"]})' for k, st in enumerate(task['steps']) if st['part'] not in by_part]
    if missing:
        raise Refusal(f'no spot in {source} for the part of {", ".join(missing)}: click a spot on that part on the '
                      'click page of the old task first, or take the step out of the new task')
    out = copy.deepcopy(clicks)
    out['task'] = task['id']
    out['spots'] = [{**copy.deepcopy(by_part[st['part']][0]), 'step': k} for k, st in enumerate(task['steps'])]
    taken = ', '.join(f'{k + 1} from {by_part[st["part"]][0]["step"] + 1}' for k, st in enumerate(task['steps']))
    line = (f'Clicks of task "{task["id"]}", written by scripts/real/extend_task.py from {source} (task '
            f'"{clicks.get("task")}") without new clicks: every step has the spot of the old step on the same part '
            f'(new step from old step: {taken}). The part clicks and the hidden marks are unchanged. The step numbers '
            f'in the notes above are those of "{clicks.get("task")}".')
    notes = clicks.get('notes')
    out['notes'] = f'{notes}\n{line}' if isinstance(notes, str) and notes else line
    problems = validate_clicks(out, task)
    if problems:
        raise Refusal(f'the clicks of {source} do not fit the new task: ' + '; '.join(problems))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('clicks', help='the clicks file of the old task (only read)')
    ap.add_argument('--task', required=True, help='the task file of the new task')
    ap.add_argument('--out', required=True, help='the clicks file to write for the new task')
    ap.add_argument('--overwrite', action='store_true', help='replace --out when it is an earlier clicks file of the new task for the same machine')
    a = ap.parse_args(argv)
    src, task_file, out = Path(a.clicks), Path(a.task), Path(a.out)
    try:
        for given, what in ((src, 'the clicks file it reads'), (task_file, 'the task file')):
            if same_file(out, given):
                raise Refusal(f'--out {out.as_posix()} is {what}: name another file to write (the old clicks are kept)')
        if out.exists() and not a.overwrite:
            raise Refusal(f'{out.as_posix()} exists: name another file, or pass --overwrite to replace it')
        task = load_task(task_file)
        try:
            clicks = json.loads(src.read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            raise Refusal(f'cannot read {src.as_posix()}: {e}') from e
        new = extend_clicks(clicks, task, src.as_posix())
        if out.exists() and not replaceable(out, new):
            raise Refusal(f'{out.as_posix()} is not a clicks file of task "{new["task"]}" for "{new.get("instance")}", so '
                          '--overwrite does not replace it: name another file, or delete that one yourself if it should go')
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(new, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')  # as the page saves
        except OSError as e:
            raise Refusal(f'cannot write {out.as_posix()}: {e}: name a file in a folder that can be written') from e
    except (Refusal, AnnotationError) as e:
        print(f'extend_task: {e}', file=sys.stderr)
        return 2
    n_new = len(new['spots']) - len(clicks['spots'])
    print(f'{out.as_posix()}: {len(new["spots"])} spots for task "{task["id"]}" from the {len(clicks["spots"])} of '
          f'"{clicks.get("task")}" ({n_new} more), {len(new.get("parts", []))} parts and {len(new.get("hidden", []))} '
          'hidden marks carried over')
    return 0


if __name__ == '__main__':
    sys.exit(main())
