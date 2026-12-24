// The uncertainty-communication layer (Section 5.4): one switchable presentation of a step's display.
//
//   plain       label at the displayed anchor (control)
//   confidence  opacity / outline / hedged wording keyed to the shown confidence
//   candidates  top-k candidate parts highlighted, label attached to the best candidate
//   reference   the authored reference splat beside the object, with the authored anchor on it
//   confirm     on low-confidence steps: "Is this the <part>?" -> yes / no walks down the candidates

import * as THREE from 'three';
import { confidenceStyle, hedged } from './lib/confidence';
import type { PartIndex } from './lib/partmap';
import { candidateHighlights, targetLabel } from './lib/placement';
import type { Telemetry } from './lib/telemetry';
import type { Anchor, PlanBlock, PlanStep, Technique, Vec3 } from './lib/types';
import { Label3D } from './render/label';
import { PartOverlay } from './render/overlay';
import { Panel3D } from './render/panel';
import type { ReferenceView } from './render/referenceView';

const ACCENT = '#7cc4ff';
const CANDIDATE_OPACITY = [0.95, 0.55, 0.35];

export class TechniqueLayer {
  readonly group = new THREE.Group();
  readonly overlay: PartOverlay;
  private labels: Label3D[] = [];
  private confirmPanel: Panel3D;
  private step: PlanStep | null = null;
  private block: PlanBlock | null = null;
  private technique: Technique = 'plain';
  private confirmRank = 0;
  confirmState: 'none' | 'asking' | 'confirmed' | 'pointing' = 'none';
  refView: ReferenceView | null = null;
  refAnchors = new Map<string, Anchor>();
  onPointingRequest: (text: string | null) => void = () => {};

  constructor(
    objectRoot: THREE.Object3D,
    private parts: PartIndex,
    private tel: Telemetry,
  ) {
    this.group.name = 'technique-layer';
    objectRoot.add(this.group);
    this.overlay = new PartOverlay(parts);
    this.group.add(this.overlay);
    this.confirmPanel = new Panel3D('', [
      { id: 'yes', text: 'Yes', color: '#1baf7a' },
      { id: 'no', text: 'No', color: '#d03b3b' },
    ], 0.16);
    this.confirmPanel.visible = false;
    this.group.add(this.confirmPanel);
  }

  /** The part map the layer draws on. */
  get partIndex(): PartIndex {
    return this.parts;
  }

  setParts(parts: PartIndex): void {
    this.parts = parts;
    this.overlay.parts = parts;
  }

  private labelDistance(): number {
    return Math.min(0.18, Math.max(0.07, 0.25 * this.parts.size()));
  }

  private addLabel(text: string, at: Vec3, style: ConstructorParameters<typeof Label3D>[3] = {}): Label3D {
    const anchor = new THREE.Vector3(...at);
    const pos = new THREE.Vector3(...this.parts.labelPosition(at, this.labelDistance()));
    const l = new Label3D(text, anchor, pos, { accent: ACCENT, width: Math.max(0.1, 0.9 * this.labelDistance()), ...style });
    this.group.add(l);
    this.labels.push(l);
    return l;
  }

  clear(): void {
    for (const l of this.labels) {
      this.group.remove(l);
      l.dispose();
    }
    this.labels = [];
    this.overlay.clearHighlights();
    this.confirmPanel.visible = false;
    this.confirmState = 'none';
    this.refView?.clearAnchor();
    if (this.refView) this.refView.visible = false;
    this.onPointingRequest(null);
  }

  show(step: PlanStep, block: PlanBlock): void {
    this.clear();
    this.step = step;
    this.block = block;
    this.technique = block.technique;
    const d = step.display;
    const badge = String(step.index + 1);
    switch (this.technique) {
      case 'confidence': {
        const s = confidenceStyle(d.confidence);
        this.addLabel(hedged(step.text, s), d.position, { opacity: s.opacity, outline: s.outline, badge });
        break;
      }
      case 'candidates': {
        // a part is highlighted once, in the style of its best candidate: two live candidates can lie on one part,
        // and the overlay keeps one highlight per part, so the later, fainter one would replace the first
        for (const h of candidateHighlights(d.candidates, CANDIDATE_OPACITY, (pid) => this.parts.resolve(pid))) {
          this.overlay.highlight(h.part, { color: ACCENT, opacity: h.opacity, box: h.box });
        }
        d.candidates.forEach((c, i) => {
          if (i === 0) this.addLabel(step.text, c.position, { badge: '1' });
          else this.addLabel('or here?', c.position, { badge: String(i + 1), opacity: 0.75, outline: 'dashed', width: 0.07, muted: true });
        });
        break;
      }
      case 'reference': {
        this.addLabel(step.text, d.position, { badge });
        const a = this.refAnchors.get(step.anchor_id);
        if (this.refView && a) {
          this.refView.visible = true;
          this.refView.showAnchor(a.part_id, a.position, step.text);
        }
        break;
      }
      case 'confirm': {
        if (step.confirm_required && d.candidates.length) {
          this.confirmRank = 0;
          this.ask();
        } else {
          this.addLabel(step.text, d.position, { badge });
        }
        break;
      }
      default:
        this.addLabel(step.text, d.position, { badge });
    }
  }

  private ask(): void {
    const step = this.step!;
    const c = step.display.candidates[this.confirmRank];
    for (const l of this.labels) {
      this.group.remove(l);
      l.dispose();
    }
    this.labels = [];
    this.overlay.clearHighlights();
    this.overlay.highlight(c.part, { color: ACCENT, opacity: 0.9, box: true });
    const partLabel = targetLabel(this.parts, step.target_part, step.part_name);
    const l = this.addLabel(`Is this the ${partLabel}?`, c.position, { outline: 'dashed', badge: '?' });
    this.confirmPanel.position.copy(l.card.position).add(new THREE.Vector3(0, -0.06, 0));
    this.confirmPanel.visible = true;
    this.confirmState = 'asking';
    this.tel.log('confirm_shown', { block: this.block?.index, step: step.index, rank: this.confirmRank + 1, part: c.part });
  }

  private answer(yes: boolean): void {
    const step = this.step!;
    const c = step.display.candidates[this.confirmRank];
    this.tel.log('confirm_response', { response: yes ? 'yes' : 'no', rank: this.confirmRank + 1, part: c.part });
    this.confirmPanel.visible = false;
    if (yes) {
      for (const l of this.labels) {
        this.group.remove(l);
        l.dispose();
      }
      this.labels = [];
      this.overlay.clearHighlights();
      this.addLabel(step.text, c.position, { badge: String(step.index + 1) });
      this.confirmState = 'confirmed';
      return;
    }
    this.confirmRank++;
    if (this.confirmRank < step.display.candidates.length) {
      this.ask();
    } else {
      this.overlay.clearHighlights();
      for (const l of this.labels) {
        this.group.remove(l);
        l.dispose();
      }
      this.labels = [];
      this.confirmState = 'pointing';
      this.onPointingRequest(`${step.text} (find the ${targetLabel(this.parts, step.target_part, step.part_name)} yourself)`);
    }
  }

  /** Handle a select ray; returns true if the layer consumed it. */
  select(raycaster: THREE.Raycaster): boolean {
    if (this.confirmPanel.visible) {
      const b = this.confirmPanel.hit(raycaster);
      if (b === 'yes' || b === 'no') {
        this.answer(b === 'yes');
        return true;
      }
    }
    return false;
  }

  hover(raycaster: THREE.Raycaster): void {
    if (this.confirmPanel.visible) this.confirmPanel.setHover(this.confirmPanel.hit(raycaster));
  }

  frame(camera: THREE.Camera): void {
    for (const l of this.labels) l.face(camera);
    if (this.confirmPanel.visible) this.confirmPanel.face(camera);
    this.refView?.face(camera);
  }

  gazeObjects(): { labels: THREE.Object3D[]; panels: THREE.Object3D[]; reference: THREE.Object3D | null } {
    return {
      labels: this.labels.map((l) => l.card),
      panels: this.confirmPanel.visible ? [this.confirmPanel] : [],
      reference: this.refView && this.refView.visible ? this.refView.hitbox : null,
    };
  }
}
