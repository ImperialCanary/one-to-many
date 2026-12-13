// A flat 3D button panel (canvas texture) that works with controller rays, hand pinch rays and the mouse.

import * as THREE from 'three';

export interface Button {
  id: string;
  text: string;
  color?: string;
}

export class Panel3D extends THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial> {
  private canvas = document.createElement('canvas');
  private texture: THREE.CanvasTexture;
  private rects: { id: string; x: number; y: number; w: number; h: number }[] = [];
  private hover: string | null = null;
  private title: string;
  buttons: Button[];

  constructor(title: string, buttons: Button[], width = 0.22) {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 240;
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    super(
      new THREE.PlaneGeometry(width, (width * canvas.height) / canvas.width),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false }),
    );
    this.canvas = canvas;
    this.texture = tex;
    this.title = title;
    this.buttons = buttons;
    this.renderOrder = 30;
    this.name = 'panel';
    this.draw();
  }

  set(title: string, buttons: Button[]): void {
    this.title = title;
    this.buttons = buttons;
    this.draw();
  }

  private draw(): void {
    const c = this.canvas;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.beginPath();
    ctx.roundRect(4, 4, c.width - 8, c.height - 8, 26);
    ctx.fillStyle = 'rgba(14,16,20,0.9)';
    ctx.fill();
    ctx.fillStyle = '#f2f4f7';
    ctx.font = '600 34px system-ui, sans-serif';
    ctx.textBaseline = 'top';
    ctx.fillText(this.title, 28, 22, c.width - 56);
    const n = Math.max(1, this.buttons.length);
    const gap = 18;
    const bw = (c.width - 56 - gap * (n - 1)) / n;
    this.rects = this.buttons.map((b, i) => ({ id: b.id, x: 28 + i * (bw + gap), y: 100, w: bw, h: 112 }));
    this.rects.forEach((r, i) => {
      const b = this.buttons[i];
      ctx.beginPath();
      ctx.roundRect(r.x, r.y, r.w, r.h, 22);
      ctx.fillStyle = this.hover === r.id ? '#ffffff' : (b.color ?? '#2a78d6');
      ctx.fill();
      ctx.fillStyle = this.hover === r.id ? '#0b0d10' : '#ffffff';
      ctx.font = '700 38px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(b.text, r.x + r.w / 2, r.y + r.h / 2, r.w - 16);
      ctx.textAlign = 'left';
    });
    this.texture.needsUpdate = true;
  }

  /** Button under a UV coordinate from a raycast intersection. */
  buttonAt(uv: THREE.Vector2): string | null {
    const x = uv.x * this.canvas.width;
    const y = (1 - uv.y) * this.canvas.height;
    const r = this.rects.find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    return r ? r.id : null;
  }

  setHover(id: string | null): void {
    if (id !== this.hover) {
      this.hover = id;
      this.draw();
    }
  }

  hit(raycaster: THREE.Raycaster): string | null {
    if (!this.visible) return null;
    const hits = raycaster.intersectObject(this, false);
    return hits.length && hits[0].uv ? this.buttonAt(hits[0].uv) : null;
  }

  face(camera: THREE.Camera): void {
    const q = new THREE.Quaternion();
    camera.getWorldQuaternion(q);
    const pq = new THREE.Quaternion();
    (this.parent ?? this).getWorldQuaternion(pq);
    this.quaternion.copy(pq.invert().multiply(q));
  }

  dispose(): void {
    this.texture.dispose();
    this.geometry.dispose();
    this.material.dispose();
  }
}
