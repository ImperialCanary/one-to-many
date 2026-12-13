// Registering the physical object: the experimenter touches each landmark (defined on the target
// instance's part map) with a controller tip, or holds an index fingertip on it for 1.5 s. A rigid
// transform object -> world is fitted (Horn) and its residual shown before accepting.

import * as THREE from 'three';
import { fitRigid, toMatrix4Array } from '../lib/math';
import type { Landmark, Vec3 } from '../lib/types';
import { Panel3D } from '../render/panel';
import type { Pointer3D, XRApp } from './app';

export interface RegistrationResult {
  matrix: number[]; // column-major 4x4, object -> world
  rms: number;
  residuals: number[];
  n: number;
}

export class Registration {
  private world: (Vec3 | null)[];
  private idx = 0;
  private panel: Panel3D;
  private dwellStart = 0;
  private dwellPos: THREE.Vector3 | null = null;
  private markers: THREE.Mesh[] = [];
  active = false;
  result: RegistrationResult | null = null;

  constructor(
    private app: XRApp,
    private landmarks: Landmark[],
    private onDone: (r: RegistrationResult) => void,
  ) {
    this.world = landmarks.map(() => null);
    this.panel = new Panel3D('', [{ id: 'skip', text: 'Skip' }]);
    this.panel.visible = false;
    app.scene.add(this.panel);
    app.onPointer((p) => this.pointer(p));
    app.onFrame(() => this.frame());
  }

  start(): void {
    if (this.landmarks.length < 3) throw new Error('registration needs at least 3 landmarks');
    this.active = true;
    this.idx = 0;
    this.world = this.landmarks.map(() => null);
    this.markers.forEach((m) => this.app.scene.remove(m));
    this.markers = [];
    this.prompt();
  }

  private prompt(): void {
    const lm = this.landmarks[this.idx];
    this.panel.set(`Touch ${lm.id}: ${lm.hint}`, [
      { id: 'undo', text: 'Undo', color: '#52514e' },
      { id: 'cancel', text: 'Cancel', color: '#d03b3b' },
    ]);
    this.panel.visible = true;
  }

  private capture(p: THREE.Vector3): void {
    this.world[this.idx] = [p.x, p.y, p.z];
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.008), new THREE.MeshBasicMaterial({ color: 0x1baf7a }));
    m.position.copy(p);
    this.app.scene.add(m);
    this.markers.push(m);
    this.idx++;
    if (this.idx >= this.landmarks.length) this.finish();
    else this.prompt();
  }

  private finish(): void {
    const src = this.landmarks.map((l) => l.position);
    const dst = this.world as Vec3[];
    const fit = fitRigid(src, dst);
    const matrix = toMatrix4Array(fit.R, fit.t);
    this.result = { matrix, rms: fit.rms, residuals: fit.residuals, n: src.length };
    this.app.setObjectTransform(new THREE.Matrix4().fromArray(matrix));
    this.panel.set(`Registered: RMS ${(fit.rms * 1000).toFixed(1)} mm`, [
      { id: 'accept', text: 'Accept', color: '#1baf7a' },
      { id: 'redo', text: 'Redo', color: '#52514e' },
    ]);
  }

  private pointer(p: Pointer3D): void {
    if (!this.active) return;
    const rc = new THREE.Raycaster(p.ray.origin, p.ray.direction);
    if (p.kind === 'select') {
      const b = this.panel.hit(rc);
      if (b === 'accept' && this.result) {
        this.active = false;
        this.panel.visible = false;
        this.markers.forEach((m) => this.app.scene.remove(m));
        this.onDone(this.result);
        return;
      }
      if (b === 'redo') return this.start();
      if (b === 'cancel') {
        this.active = false;
        this.panel.visible = false;
        return;
      }
      if (b === 'undo') {
        if (this.idx > 0) {
          this.idx--;
          const m = this.markers.pop();
          if (m) this.app.scene.remove(m);
          this.prompt();
        }
        return;
      }
      if (!p.hand && this.idx < this.landmarks.length) this.capture(p.ray.origin.clone());
    }
  }

  private frame(): void {
    if (!this.active) return;
    const head = this.app.headPose();
    this.panel.position.copy(head.position).addScaledVector(head.forward, 0.5).add(new THREE.Vector3(0, -0.12, 0));
    this.panel.face(this.app.viewCamera());
    if (this.idx >= this.landmarks.length) return;
    const tip = this.app.fingertip(1) ?? this.app.fingertip(0);
    if (!tip) {
      this.dwellPos = null;
      return;
    }
    const now = performance.now();
    if (!this.dwellPos || this.dwellPos.distanceTo(tip) > 0.006) {
      this.dwellPos = tip.clone();
      this.dwellStart = now;
    } else if (now - this.dwellStart > 1500) {
      this.capture(tip.clone());
      this.dwellPos = null;
    }
  }
}
