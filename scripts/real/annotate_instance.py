"""Turn hand clicks on a real capture into an annotated instance: the right spot of every task step, the physical
part of every Gaussian, held-out evaluation frames, named lifted parts and a guidance package. This is what the
evaluation and the server score against, instead of a point derived on a lifted part.

Usage (repo root):
  annotate_instance.py INSTANCE --clicks FILE --task FILE [--stages a,b,...] [--masks sam|lifted] [--lifted lifted]
                       [--model NAME] [--category NAME] [--rest body|none] [--device cuda] [--force]
                       [--keep-bad-spots] [--name-min-share 0.6]

INSTANCE  the instance folder (scripts/real/prep_instance.py), lifted (python -m cwar lift)
--clicks  the clicks file written by the click page (cw-clicks; seeds: scripts/real/clicks_*.json)
--task    the task file (cw-task: scripts/real/task_espresso.json)
--stages  any of spots,parts,object,live,names,guidance (default: all, always in this order). Each stage reads what
          the earlier ones wrote, so one can be run again alone; it refuses when those outputs no longer fit the
          splat, the clicks or the part map (--force turns that into a warning).
            spots     3D point of every clicked spot, and its check in the second view
            parts     a mask per part and frame, voted onto the Gaussians -> gt_part.npy
            object    object.json (parts table, task, anchors_gt)
            live      live/ from heldout/ (needs held-out views: train_splat.py --holdout-every, prep_instance.py)
            names     the lifted parts named after the physical parts
            guidance  the guidance package (guidance.json, or guidance.<folder>.json for another part-map folder)
--masks   sam (default: the clicks prompt SAM, weights from CWAR_MODELS_DIR) or lifted (the lifted parts under the
          clicks, as name_parts.py did)
--lifted  the part-map folder to name and author on (default lifted; lifted_raw after an in-place merge)
--rest    the part that takes every Gaussian no clicked part claims (default body); none leaves them unlabelled
--model   the product model, when the clicks file does not give it; --category the category (default: the folder
          above INSTANCE)
--name-min-share  stage names: a lifted piece is named after the physical part holding at least this share of it
          (default 0.6). When the summary says a part's piece is shared with its neighbour (a button and the panel
          round it in one piece), a lower share names the piece after the part when the part is the largest share
          of its piece (the warning says when no share can); the piece then also stands for what else is in it,
          which the warning shows. Run --stages names,guidance after changing it.

Writes INSTANCE/annotation/: report.json (everything that was decided), clicks.json and task.json (what was used),
masks/, check/*.jpg (look at these: left the masks and clicks, right the labels of the Gaussians and the spots).
Exits with 2 and the list of problems when the clicks, the task or the instance cannot be used. A spot that failed
its second view, or that does not lie on its part, is not a problem of that kind: the run exits with 0, the step
gets no spot, and the summary lists it under SPOT NOT USED (--keep-bad-spots keeps such points as they were clicked;
they are then scored against like confirmed ones). Steps are numbered from 1 in what this prints, as on the click
page and in the check pictures; the files count them from 0."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from cwar.capture.annotate import STAGES, AnnotateConfig, AnnotationError, annotate_instance, summary  # noqa: E402
from cwar.util import setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('instance')
    ap.add_argument('--clicks', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--stages', default=','.join(STAGES), help='comma-separated: ' + ', '.join(STAGES))
    ap.add_argument('--masks', default='sam', choices=('sam', 'lifted'))
    ap.add_argument('--lifted', default='lifted', help='part-map folder inside the instance')
    ap.add_argument('--model', default=None)
    ap.add_argument('--category', default=None)
    ap.add_argument('--rest', default='body', help='name of the rest part, or none')
    ap.add_argument('--device', default=None, help='cuda or cpu (default: CWAR_DEVICE, else cuda when there is one)')
    ap.add_argument('--force', action='store_true', help='run on earlier outputs that are out of date (warn only)')
    ap.add_argument('--keep-bad-spots', action='store_true',
                    help='keep the position of a spot that failed its second view or lies off its part')
    ap.add_argument('--name-min-share', type=float, default=AnnotateConfig.name_min_share,
                    help='stage names: the share of a lifted piece its physical part must hold to name it (default %(default)s)')
    a = ap.parse_args(argv)
    if not 0.0 < a.name_min_share <= 1.0:
        ap.error('--name-min-share must be above 0 and at most 1')
    setup_logging('WARNING')
    try:
        report = annotate_instance(a.instance, a.clicks, a.task, stages=[s.strip() for s in a.stages.split(',') if s.strip()],
                                   masks=a.masks, lifted=a.lifted, model=a.model, category=a.category,
                                   rest=None if a.rest.lower() == 'none' else a.rest, device=a.device, strict=not a.force,
                                   cfg=AnnotateConfig(keep_bad_spots=a.keep_bad_spots, name_min_share=a.name_min_share))
    except AnnotationError as e:
        print(f'annotate_instance: stopped on {len(e.problems)} problem(s):', file=sys.stderr)
        for p in e.problems:
            print(f'  - {p}', file=sys.stderr)
        return 2
    print(summary(report))
    print(f"report: {(Path(a.instance) / 'annotation' / 'report.json').as_posix()}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
