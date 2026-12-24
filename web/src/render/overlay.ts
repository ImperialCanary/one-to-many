// Highlights on the physical object (or its desktop stand-in): glowing surface samples of a part,
// optionally with an oriented box. Used for candidate highlighting (technique b) and AOI debugging.

import * as THREE from 'three';
import type { PartIndex } from '../lib/partmap';

export interface HighlightStyle {
  color: THREE.ColorRepresentation;
  opacity: number;
  size?: number; // point size in pixels
  box?: boolean;
}

/**
 * Most surface samples a highlight draws per part. Exports before 2026-12-22 carried 400 random samples per
 * part, and a highlight drew them all: a speckle on a large part. Exports now carry one sample per 4 mm voxel
 * (about 10 000 on a machine's body). Drawn in full, a large part's highlight turns into a solid region while
 * a small part's stays as it was, which would change the stimulus by part size. Drawing at most this many
 * keeps every part's highlight close to what it was: on the real machines a body's highlight covers 1.2 to
 * 1.4 times the pixels it did, against 5.6 to 6.9 times when every sample is drawn.
 */
export const HIGHLIGHT_MAX_POINTS = 400;

/** At most `max` of a part's samples (xyz triples), evenly through the list: deterministic, all if fewer. */
export function displaySamples(pts: Float32Array, max = HIGHLIGHT_MAX_POINTS): Float32Array {
  const n = pts.length / 3;
  if (n <= max) return pts.slice();
  const out = new Float32Array(3 * max);
  for (let j = 0; j < max; j++) {
    const i = 3 * Math.floor((j * n) / max);
    out.set(pts.subarray(i, i + 3), 3 * j);
  }
  return out;
}

export class PartOverlay extends THREE.Group {
  private items = new Map<number, THREE.Object3D[]>();

  constructor(public parts: PartIndex) {
    super();
    this.name = 'part-overlay';
  }

  highlight(pid: number, style: HighlightStyle): void {
    this.unhighlight(pid);
    const pts = this.parts.points(pid);
    const objs: THREE.Object3D[] = [];
    if (pts.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(displaySamples(pts), 3));
      const m = new THREE.PointsMaterial({
        color: style.color, size: style.size ?? 7, sizeAttenuation: false, transparent: true,
        opacity: style.opacity, depthTest: false, blending: THREE.AdditiveBlending,
      });
      const p = new THREE.Points(g, m);
      p.renderOrder = 15;
      objs.push(p);
    }
    const part = this.parts.part(pid);
    if (style.box && part) {
      const ax = part.obb_axes;
      const h = part.obb_half;
      const box = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * h[0] + 0.01, 2 * h[1] + 0.01, 2 * h[2] + 0.01)),
        new THREE.LineBasicMaterial({ color: style.color, transparent: true, opacity: style.opacity, depthTest: false }),
      );
      const basis = new THREE.Matrix4().makeBasis(
        new THREE.Vector3(...ax[0]), new THREE.Vector3(...ax[1]), new THREE.Vector3(...ax[2]));
      box.quaternion.setFromRotationMatrix(basis);
      box.position.set(...part.obb_center);
      box.renderOrder = 15;
      objs.push(box);
    }
    objs.forEach((o) => this.add(o));
    this.items.set(pid, objs);
  }

  unhighlight(pid: number): void {
    for (const o of this.items.get(pid) ?? []) {
      this.remove(o);
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      (m.material as THREE.Material | undefined)?.dispose();
    }
    this.items.delete(pid);
  }

  clearHighlights(): void {
    for (const pid of [...this.items.keys()]) this.unhighlight(pid);
  }
}
