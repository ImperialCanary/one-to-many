// Technique (c): the authored reference -- the photorealistic semantic splat of the *other* instance --
// as a manipulable miniature beside the physical object, with the authored anchor and part shown on it.

import * as THREE from 'three';
import { Label3D } from './label';
import type { SplatMesh } from './splat';

export class ReferenceView extends THREE.Group {
  readonly splat: SplatMesh;
  private holder = new THREE.Group();
  private label: Label3D | null = null;
  private base: THREE.LineSegments;
  readonly hitbox: THREE.Mesh;
  grabbed = false;

  constructor(splat: SplatMesh, size = 0.32) {
    super();
    this.name = 'reference-view';
    this.splat = splat;
    const b = splat.data.bounds;
    const ext = new THREE.Vector3(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
    const s = size / Math.max(ext.x, ext.y, ext.z, 1e-3);
    const center = new THREE.Vector3((b.min[0] + b.max[0]) / 2, b.min[1], (b.min[2] + b.max[2]) / 2);
    this.holder.scale.setScalar(s);
    this.holder.position.copy(center.clone().multiplyScalar(-s));
    this.holder.add(splat);
    this.add(this.holder);
    const footprint = new THREE.BoxGeometry(ext.x * s + 0.02, 0.002, ext.z * s + 0.02);
    this.base = new THREE.LineSegments(new THREE.EdgesGeometry(footprint),
      new THREE.LineBasicMaterial({ color: 0x9aa4b2, transparent: true, opacity: 0.6 }));
    this.add(this.base);
    this.hitbox = new THREE.Mesh(new THREE.BoxGeometry(ext.x * s + 0.04, ext.y * s + 0.04, ext.z * s + 0.04),
      new THREE.MeshBasicMaterial({ visible: false }));
    this.hitbox.position.y = (ext.y * s) / 2;
    this.hitbox.name = 'reference-hitbox';
    this.add(this.hitbox);
  }

  /** Show the authored anchor (reference frame) and tint its part. */
  showAnchor(part: number, positionRef: [number, number, number], text: string): void {
    this.splat.clearTints();
    this.splat.setPartTint(part, 0x7cc4ff, 0.6);
    this.splat.setDimOthers(0.35);
    if (this.label) {
      this.holder.remove(this.label);
      this.label.dispose();
    }
    const s = this.holder.scale.x;
    const a = new THREE.Vector3(...positionRef);
    const up = a.clone().add(new THREE.Vector3(0, 0.06 / s, 0));
    this.label = new Label3D(text, a, up, { width: 0.1 / s, accent: '#7cc4ff', badge: 'ref' });
    this.holder.add(this.label);
  }

  clearAnchor(): void {
    this.splat.clearTints();
    this.splat.setDimOthers(0);
    if (this.label) {
      this.holder.remove(this.label);
      this.label.dispose();
      this.label = null;
    }
  }

  face(camera: THREE.Camera): void {
    this.label?.face(camera);
  }
}
