"""Bake a scored transfer result (transfer_demo.py output) into a one-block session plan for the runtime's
desktop simulation. Positions are in the target instance's frame, exactly as the transfer returned them.
The step is pinned at the scored placement; the live candidates follow it as "or here?" tags.

Usage (repo root): build_plan.py TRANSFER_JSON GUIDANCE_JSON TARGET_KEY REFERENCE_KEY TECHNIQUE OUT_PLAN"""
import json, sys
from pathlib import Path

tr = json.loads(Path(sys.argv[1]).read_text())
gd = json.loads(Path(sys.argv[2]).read_text())
target, reference, technique, out = sys.argv[3], sys.argv[4], sys.argv[5], Path(sys.argv[6])
tpm = json.loads((Path('data/instances') / target / 'partmap.json').read_text())
name_of = {p['id']: p.get('name') or '' for p in tpm['parts']}
anchors = {a['id']: a for a in gd['anchors']}
steps = []
for k, p in enumerate(tr['placements']):
    a = anchors[p['anchor_id']]
    cls = p.get('error_class') or 'correct'
    cands = [{'part': c.get('part'), 'name': name_of.get(c.get('part'), ''), 'prob': c['prob'], 'position': c.get('xyz_object')}
             for c in p.get('candidates', []) if c.get('xyz_object') is not None]
    # The candidates technique pins the step on the first entry. For a geometry fallback that entry would be a live
    # region the matcher gave to another reference part, not the scored placement, so put the placement first.
    # Its 'prob' is the reported confidence, which for a fallback is P(not visible) (see data/results/real/improvements.md).
    if p['source'] != 'match' and p.get('xyz_object') is not None:
        lp = p.get('landed_part')
        cands.insert(0, {'part': lp, 'name': name_of.get(lp, '') if lp is not None else '', 'prob': p['confidence'],
                         'position': p['xyz_object'], 'placed': True})
    steps.append({'index': k, 'step_id': f's{k + 1}', 'anchor_id': a['id'], 'text': a['content']['text'], 'part_name': a['part_name'],
                  'target_part': p.get('target_part'),
                  'display': {'kind': cls, 'error_class': cls, 'semantic_kind': p.get('semantic_kind'), 'target_part': p.get('target_part'),
                              'target_name': a['part_name'], 'displayed_part': p.get('landed_part'),
                              'displayed_name': name_of.get(p.get('landed_part'), '') if p.get('landed_part') is not None else '',
                              'position': p.get('xyz_object'), 'true_position': p.get('true_position'), 'offset_m': p.get('distance_m'),
                              'direction': None, 'confidence': p['confidence'], 'verified_class': cls, 'candidates': cands,
                              'source': p['source']},
                  'confirm_required': False})
plan = {'format': 'cw-session-plan', 'version': 1, 'study': 'real', 'factor': 'technique', 'participant': 'pilot', 'index': 0,
        'sequence': [0], 'seed': 0, 'profile': 'full', 'questionnaires': {'pre': [], 'post': []},
        'blocks': [{'index': 0, 'condition': technique, 'technique': technique, 'task': f"{gd['id']}@{target}",
                    'target_instance': target, 'reference_instance': reference, 'guidance': gd['id'], 'steps': steps, 'questionnaires': []}]}
out.write_text(json.dumps(plan, indent=1))
print(f'{len(steps)} steps ->', out)
