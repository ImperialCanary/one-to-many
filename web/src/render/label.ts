// World-space labels for situated guidance: a billboarded text card, a leader line and an anchor marker.

import * as THREE from 'three';

export interface LabelStyle {
  opacity: number;
  outline: 'solid' | 'dashed' | 'dotted' | 'none';
  accent: string; // CSS colour of the outline / marker
  badge?: string; // e.g. step number or candidate rank
  width?: number; // metres
  muted?: boolean;
}

const DEFAULT: LabelStyle = { opacity: 1, outline: 'solid', accent: '#7cc4ff', width: 0.16 };

function wrap(ctx: CanvasRenderingContext2D, text: string, maxW: number): string[] {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let cur = '';
  for (const w of words) {
    const t = cur ? `${cur} ${w}` : w;
    if (ctx.measureText(t).width > maxW && cur) {
      lines.push(cur);
      cur = w;
    } else cur = t;
  }
  if (cur) lines.push(cur);
  return lines.slice(0, 4);
}

export function drawCard(text: string, style: LabelStyle, canvas = document.createElement('canvas')): HTMLCanvasElement {
  const W = 512;
  const pad = 26;
  const ctx = canvas.getContext('2d')!;
  ctx.font = '600 34px system-ui, -apple-system, Segoe UI, sans-serif';
  const badgeW = style.badge ? 64 : 0;
  const lines = wrap(ctx, text, W - 2 * pad - badgeW);
  const H = Math.max(96, pad * 2 + lines.length * 44);
  canvas.width = W;
  canvas.height = H;
  ctx.font = '600 34px system-ui, -apple-system, Segoe UI, sans-serif';
  ctx.clearRect(0, 0, W, H);
  const r = 22;
  ctx.beginPath();
  ctx.roundRect(4, 4, W - 8, H - 8, r);
  ctx.fillStyle = style.muted ? 'rgba(20,22,26,0.62)' : 'rgba(14,16,20,0.86)';
  ctx.fill();
  if (style.outline !== 'none') {
    ctx.lineWidth = 6;
    ctx.strokeStyle = style.accent;
    ctx.setLineDash(style.outline === 'dashed' ? [26, 14] : style.outline === 'dotted' ? [6, 12] : []);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  let x = pad;
  if (style.badge) {
    ctx.beginPath();
    ctx.arc(pad + 22, H / 2, 24, 0, Math.PI * 2);
    ctx.fillStyle = style.accent;
    ctx.fill();
    ctx.fillStyle = '#0b0d10';
    ctx.font = '700 28px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(style.badge, pad + 22, H / 2 + 1);
    ctx.textAlign = 'left';
    ctx.font = '600 34px system-ui, -apple-system, Segoe UI, sans-serif';
    x += badgeW;
  }
  ctx.fillStyle = '#f2f4f7';
  ctx.textBaseline = 'top';
  lines.forEach((ln, i) => ctx.fillText(ln, x, pad + 4 + i * 44));
  return canvas;
}

export class Label3D extends THREE.Group {
  readonly card: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  readonly marker: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>;
  readonly ring: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  readonly leader: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private texture: THREE.CanvasTexture;
  private style: LabelStyle;
  text: string;

  constructor(text: string, anchorLocal: THREE.Vector3, labelLocal: THREE.Vector3, style: Partial<LabelStyle> = {}) {
    super();
    this.style = { ...DEFAULT, ...style };
    this.text = text;
    const canvas = drawCard(text, this.style);
    this.texture = new THREE.CanvasTexture(canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    const w = this.style.width ?? 0.16;
    const h = (w * canvas.height) / canvas.width;
    this.card = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, opacity: this.style.opacity, depthTest: false }),
    );
    this.card.renderOrder = 20;
    this.card.position.copy(labelLocal);
    this.card.name = 'label-card';
    const accent = new THREE.Color(this.style.accent);
    this.marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.0055, 16, 12),
      new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: this.style.opacity, depthTest: false }),
    );
    this.marker.position.copy(anchorLocal);
    this.marker.renderOrder = 21;
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.009, 0.0125, 32),
      new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0.8 * this.style.opacity, side: THREE.DoubleSide, depthTest: false }),
    );
    this.ring.position.copy(anchorLocal);
    this.ring.renderOrder = 21;
    const g = new THREE.BufferGeometry().setFromPoints([anchorLocal, labelLocal]);
    this.leader = new THREE.Line(g, new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.9 * this.style.opacity, depthTest: false }));
    this.leader.renderOrder = 19;
    this.add(this.leader, this.marker, this.ring, this.card);
  }

  setText(text: string, style: Partial<LabelStyle> = {}): void {
    this.text = text;
    this.style = { ...this.style, ...style };
    drawCard(text, this.style, this.texture.image as HTMLCanvasElement);
    this.texture.needsUpdate = true;
    const w = this.style.width ?? 0.16;
    const c = this.texture.image as HTMLCanvasElement;
    this.card.geometry.dispose();
    this.card.geometry = new THREE.PlaneGeometry(w, (w * c.height) / c.width);
    this.card.material.opacity = this.style.opacity;
  }

  moveAnchor(anchorLocal: THREE.Vector3, labelLocal: THREE.Vector3): void {
    this.marker.position.copy(anchorLocal);
    this.ring.position.copy(anchorLocal);
    this.card.position.copy(labelLocal);
    this.leader.geometry.setFromPoints([anchorLocal, labelLocal]);
  }

  /** Face the viewer (call every frame with the world-space camera). */
  face(camera: THREE.Camera): void {
    const q = new THREE.Quaternion();
    camera.getWorldQuaternion(q);
    const parentQ = new THREE.Quaternion();
    this.getWorldQuaternion(parentQ);
    const local = parentQ.invert().multiply(q);
    this.card.quaternion.copy(local);
    this.ring.quaternion.copy(local);
  }

  dispose(): void {
    this.texture.dispose();
    this.card.geometry.dispose();
    this.card.material.dispose();
    this.marker.geometry.dispose();
    this.marker.material.dispose();
    this.ring.geometry.dispose();
    this.ring.material.dispose();
    this.leader.geometry.dispose();
    this.leader.material.dispose();
  }
}
