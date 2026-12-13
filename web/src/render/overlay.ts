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
      g.setAttribute('position', new THREE.BufferAttribute(pts.slice(), 3));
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
