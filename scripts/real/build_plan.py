"""Bake a scored transfer result (transfer_demo.py output) into a one-block session plan for the runtime's
desktop simulation. Positions are in the target instance's frame, exactly as the transfer returned them.

The step is pinned at the scored placement: the candidates are listed in display order, the placement first and
flagged 'placed', the live alternatives after it as "or here?" tags. The server sends them in that order; for a
transfer file written before it did, the order is rebuilt here. A step the transfer could not place in 3D gets no
display at all (the runtime then draws nothing for it, tells the participant to find the part, and logs it as missing).

Under the confirm technique a step asks for confirmation by the server's rule ('confirm_required' of the
placement): always for a placement that is not a matched part (a geometry fallback, a dense spot match), and for
a match whose confidence is below the study default (StudyConfig.confirm_threshold). Older transfer files carry
no flag, and the same rule is applied here.

The step's target part (its id, 'part_name' and the display's 'target_name') is the part the server scored the step
against: the part of the hand-marked spot, which need not be the part named like the lifted reference piece the
anchor was authored on (a power switch authored on the piece "body"). A step the server had no truth for keeps the
target's part of the anchor's part name. A part that is not known is written as -1, never null: the web app reads
-1 as "no part".

A step the server could not score (no hand-marked spot and no target part of the anchor's name: its 'target_part' is
null) is written with 'scored' false, display kind 'unscored' (its error_class stays 'correct', the only class the web
app has for "no error found"), no offset and no true position; its displayed part is the part of the placement's own
candidate. The runtime logs 'scored' with the step_start, and python/cwar/study/process.py leaves such steps out of
the correct and error counts (error class 'unscored'). Scored steps
carry 'scored' true.

Usage (repo root): build_plan.py TRANSFER_JSON GUIDANCE_JSON TARGET_KEY REFERENCE_KEY TECHNIQUE OUT_PLAN"""
import json, sys
from pathlib import Path

sys.path.insert(0, 'python')
from cwar.study.design import StudyConfig  # noqa: E402

tr = json.loads(Path(sys.argv[1]).read_text())
gd = json.loads(Path(sys.argv[2]).read_text())
target, reference, technique, out = sys.argv[3], sys.argv[4], sys.argv[5], Path(sys.argv[6])
tpm = json.loads((Path('data/instances') / target / 'partmap.json').read_text())
name_of = {p['id']: p.get('name') or '' for p in tpm['parts']}
id_of = {p['name']: p['id'] for p in tpm['parts'] if p.get('name')}
confirm_threshold = StudyConfig.__dataclass_fields__['confirm_threshold'].default
anchors = {a['id']: a for a in gd['anchors']}


def part(pid):
    """A part id as the plan holds it: -1 where there is none."""
    return -1 if pid is None else pid


def target_of(p, a):
    """(id, name) of the step's target part: the one the server scored against, else the target's part of the anchor's name."""
    tp = p.get('target_part')
    if tp is not None:
        return tp, name_of.get(tp) or a['part_name']
    return id_of.get(a['part_name'], -1), a['part_name']


def display_candidates(p):
    """The placement's candidates that have a 3D position, the scored placement first and flagged 'placed'."""
    listed = [dict(c) for c in p.get('candidates', []) if c.get('xyz_object') is not None]
    own = next((i for i, c in enumerate(listed) if c.get('placed')), None)
    if own is None and p.get('xyz_object') is not None:
        # A transfer file from before the server listed the placement first. The matcher's order is by probability:
        # a geometry fallback has no entry of its own (every listed region belongs to another reference part), and a
        # match can be the part's second choice. Its 'prob' is the reported confidence: the fallback hit rate, or in
        # files from before that change P(not visible) (docs/real-capture-improvements.md, cause 5).
        if p['source'] == 'match' and p.get('region', -1) >= 0:
            own = next((i for i, c in enumerate(listed) if c.get('region') == p['region']), None)
        if own is None:
            listed.insert(0, {'part': p.get('landed_part'), 'prob': p['confidence'], 'xyz_object': p['xyz_object']})
            own = 0
    if own is not None:
        listed.insert(0, {**listed.pop(own), 'placed': True})
    return [{'part': part(c.get('part')), 'name': name_of.get(c.get('part'), ''), 'prob': c['prob'], 'position': c['xyz_object'],
             **({'placed': True} if c.get('placed') else {})} for c in listed]


def confirm_required(p):
    if technique != 'confirm' or p.get('xyz_object') is None:
        return False
    if p.get('confirm_required') is not None:      # the server's decision
        return bool(p['confirm_required'])
    return p['source'] != 'match' or p['confidence'] < confirm_threshold


steps = []
for k, p in enumerate(tr['placements']):
    a = anchors[p['anchor_id']]
    scored = p.get('target_part') is not None
    cls = p.get('error_class') or 'correct'
    target_part, target_name = target_of(p, a)
    display = None
    if p.get('xyz_object') is not None:
        candidates = display_candidates(p)
        if scored:
            shown = part(p.get('landed_part'))
        else:  # no truth: the server left landed_part null; the part under the marker is its own candidate's
            shown = next((c['part'] for c in candidates if c.get('placed')), -1)
        display = {'kind': cls if scored else 'unscored', 'error_class': cls, 'semantic_kind': p.get('semantic_kind'),
                   'target_part': target_part, 'target_name': target_name, 'displayed_part': shown,
                   'displayed_name': name_of.get(shown, '') if shown >= 0 else '', 'position': p['xyz_object'],
                   'true_position': p.get('true_position') if scored else None, 'offset_m': p.get('distance_m') if scored else None,
                   'direction': None, 'confidence': p['confidence'], 'verified_class': cls, 'candidates': candidates,
                   'source': p['source'], 'p_not_visible': p.get('p_not_visible')}
    steps.append({'index': k, 'step_id': f's{k + 1}', 'anchor_id': a['id'], 'text': a['content']['text'], 'part_name': target_name,
                  'target_part': target_part, 'display': display, 'confirm_required': confirm_required(p), 'scored': scored})
plan = {'format': 'cw-session-plan', 'version': 1, 'study': 'real', 'factor': 'technique', 'participant': 'pilot', 'index': 0,
        'sequence': [0], 'seed': 0, 'profile': 'full', 'questionnaires': {'pre': [], 'post': []},
        'blocks': [{'index': 0, 'condition': technique, 'technique': technique, 'task': f"{gd['id']}@{target}",
                    'target_instance': target, 'reference_instance': reference, 'guidance': gd['id'], 'steps': steps, 'questionnaires': []}]}
out.write_text(json.dumps(plan, indent=1))
print(f'{len(steps)} steps ->', out)
