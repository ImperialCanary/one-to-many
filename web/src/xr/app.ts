// three.js + WebXR shell shared by the authoring tool and the participant runtime.
// Desktop: orbit camera and mouse picking. Quest 3: immersive-ar (passthrough) or immersive-vr with
// controllers or hand tracking. Every pointer source is reported through one event stream.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export type PointerKind = 'select' | 'move' | 'squeezestart' | 'squeezeend' | 'selectstart' | 'selectend';

export interface Pointer3D {
  kind: PointerKind;
  ray: THREE.Ray;
  source: string; // 'mouse' | 'left' | 'right'
  hand: boolean;
  object?: THREE.Object3D; // controller space (for grabbing)
}

export interface XRAppOptions {
  background?: THREE.ColorRepresentation;
  ar?: boolean;
  vr?: boolean;
}

export class XRApp {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  /** Object frame -> world. Registration (or identity in desktop simulation) sets its matrix. */
  readonly objectRoot = new THREE.Group();
  readonly controllers: THREE.XRTargetRaySpace[] = [];
  readonly hands: THREE.XRHandSpace[] = [];
  private frameCbs: ((dt: number, t: number) => void)[] = [];
  private pointerCbs: ((p: Pointer3D) => void)[] = [];
  private clock = new THREE.Clock();
  private downAt: { x: number; y: number } | null = null;
  private handedness: string[] = ['left', 'right'];
  private isHand: boolean[] = [false, false];
  private background: THREE.Color;
  mode: 'desktop' | 'ar' | 'vr' = 'desktop';

  constructor(readonly container: HTMLElement, readonly opts: XRAppOptions = {}) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.xr.enabled = true;
    container.appendChild(this.renderer.domElement);
    this.background = new THREE.Color(opts.background ?? 0x1d2026);
    this.scene.background = this.background;
    this.camera = new THREE.PerspectiveCamera(60, container.clientWidth / Math.max(container.clientHeight, 1), 0.01, 60);
    this.camera.position.set(1.2, 1.3, 1.6);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.5, 0);
    this.controls.enableDamping = true;
    this.objectRoot.name = 'object-root';
    this.objectRoot.matrixAutoUpdate = false;
    this.scene.add(this.objectRoot);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 2));
    const grid = new THREE.GridHelper(4, 40, 0x3a3f4a, 0x2a2e36);
    grid.name = 'floor-grid';
    this.scene.add(grid);
    this.setupControllers();
    this.setupMouse();
    new ResizeObserver(() => this.resize()).observe(container);
    this.renderer.xr.addEventListener('sessionstart', () => {
      const s = this.renderer.xr.getSession();
      this.mode = s && (s as XRSession & { environmentBlendMode?: string }).environmentBlendMode !== 'opaque' ? 'ar' : 'vr';
      if (this.mode === 'ar') {
        this.scene.background = null;
        grid.visible = false;
      }
    });
    this.renderer.xr.addEventListener('sessionend', () => {
      this.mode = 'desktop';
      this.scene.background = this.background;
      grid.visible = true;
    });
  }

  private resize(): void {
    const w = this.container.clientWidth;
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private setupControllers(): void {
    for (let i = 0; i < 2; i++) {
      const c = this.renderer.xr.getController(i);
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1)]),
        new THREE.LineBasicMaterial({ color: 0x9fd0ff, transparent: true, opacity: 0.7 }),
      );
      line.scale.z = 1.5;
      line.name = 'ray';
      c.add(line);
      c.addEventListener('connected', (e) => {
        const src = (e as unknown as { data: XRInputSource }).data;
        this.handedness[i] = src.handedness;
        this.isHand[i] = !!src.hand;
        line.visible = !src.hand;
      });
      for (const kind of ['select', 'selectstart', 'selectend', 'squeezestart', 'squeezeend'] as const) {
        c.addEventListener(kind, () => this.emit({ kind, ray: this.controllerRay(i), source: this.handedness[i], hand: this.isHand[i], object: c }));
      }
      this.scene.add(c);
      this.controllers.push(c);
      const hand = this.renderer.xr.getHand(i);
      this.scene.add(hand);
      this.hands.push(hand);
    }
  }

  controllerRay(i: number): THREE.Ray {
    const c = this.controllers[i];
    c.updateMatrixWorld();
    const origin = new THREE.Vector3().setFromMatrixPosition(c.matrixWorld);
    const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(c.getWorldQuaternion(new THREE.Quaternion()));
    return new THREE.Ray(origin, dir.normalize());
  }

  private setupMouse(): void {
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', (e) => (this.downAt = { x: e.clientX, y: e.clientY }));
    el.addEventListener('pointerup', (e) => {
      if (this.downAt && Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y) < 5) {
        this.emit({ kind: 'select', ray: this.mouseRay(e), source: 'mouse', hand: false });
      }
      this.downAt = null;
    });
    el.addEventListener('pointermove', (e) => this.emit({ kind: 'move', ray: this.mouseRay(e), source: 'mouse', hand: false }));
  }

  mouseRay(e: { clientX: number; clientY: number }): THREE.Ray {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    const rc = new THREE.Raycaster();
    rc.setFromCamera(ndc, this.camera);
    return rc.ray.clone();
  }

  private emit(p: Pointer3D): void {
    for (const cb of this.pointerCbs) cb(p);
  }

  onPointer(cb: (p: Pointer3D) => void): void {
    this.pointerCbs.push(cb);
  }

  onFrame(cb: (dt: number, t: number) => void): void {
    this.frameCbs.push(cb);
  }

  /** The camera that is actually rendering (the XR camera while presenting). */
  viewCamera(): THREE.Camera {
    return this.renderer.xr.isPresenting ? this.renderer.xr.getCamera() : this.camera;
  }

  headPose(): { position: THREE.Vector3; quaternion: THREE.Quaternion; forward: THREE.Vector3 } {
    const cam = this.viewCamera();
    cam.updateMatrixWorld();
    const position = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
    const quaternion = cam.getWorldQuaternion(new THREE.Quaternion());
    return { position, quaternion, forward: new THREE.Vector3(0, 0, -1).applyQuaternion(quaternion) };
  }

  /** World position of an index fingertip (hand tracking), or null. */
  fingertip(i: number): THREE.Vector3 | null {
    const hand = this.hands[i] as THREE.XRHandSpace & { joints: Record<string, THREE.Object3D & { visible: boolean }> };
    const tip = hand?.joints?.['index-finger-tip'];
    if (!tip || !tip.visible) return null;
    return new THREE.Vector3().setFromMatrixPosition(tip.matrixWorld);
  }

  /** World position of a controller's tip (ray origin), when a controller (not a hand) is tracked. */
  controllerTip(i: number): THREE.Vector3 | null {
    if (this.isHand[i] || !this.renderer.xr.isPresenting) return null;
    return this.controllerRay(i).origin;
  }

  setObjectTransform(m: THREE.Matrix4): void {
    this.objectRoot.matrix.copy(m);
    this.objectRoot.matrixWorldNeedsUpdate = true;
  }

  frameObject(center: THREE.Vector3, size: number): void {
    this.controls.target.copy(center);
    const dir = new THREE.Vector3(0.6, 0.55, 1).normalize();
    this.camera.position.copy(center).addScaledVector(dir, Math.max(size, 0.3) * 1.25);
    this.camera.near = Math.max(0.005, size / 200);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  async addXRButtons(bar: HTMLElement, features: { optional?: string[] } = {}): Promise<void> {
    const xr = (navigator as Navigator & { xr?: XRSystem }).xr;
    if (!xr) {
      const note = document.createElement('span');
      note.className = 'muted';
      note.textContent = window.isSecureContext ? 'WebXR not available in this browser' : 'WebXR needs HTTPS or localhost';
      bar.appendChild(note);
      return;
    }
    const optional = features.optional ?? ['hand-tracking', 'anchors', 'hit-test'];
    for (const mode of ['immersive-ar', 'immersive-vr'] as const) {
      if ((mode === 'immersive-ar' && this.opts.ar === false) || (mode === 'immersive-vr' && this.opts.vr === false)) continue;
      let ok = false;
      try {
        ok = await xr.isSessionSupported(mode);
      } catch {
        ok = false;
      }
      if (!ok) continue;
      const b = document.createElement('button');
      b.textContent = mode === 'immersive-ar' ? 'Enter AR (passthrough)' : 'Enter VR';
      b.onclick = async () => {
        const s = await xr.requestSession(mode, { requiredFeatures: ['local-floor'], optionalFeatures: optional });
        this.renderer.xr.setReferenceSpaceType('local-floor');
        await this.renderer.xr.setSession(s);
      };
      bar.appendChild(b);
    }
  }

  start(): void {
    this.renderer.setAnimationLoop((t) => {
      const dt = this.clock.getDelta();
      if (!this.renderer.xr.isPresenting) this.controls.update();
      for (const cb of this.frameCbs) cb(dt, t);
      this.renderer.render(this.scene, this.camera);
    });
  }
}
