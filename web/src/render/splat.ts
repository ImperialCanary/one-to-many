// Gaussian-splat rendering for three.js / WebXR.
//
// Each Gaussian is an instanced quad. The vertex shader projects the 3D covariance exactly as the
// Python rasterizer does (EWA: Sigma2D = J W Sigma W^T J^T + 0.3 px^2 low-pass), eigen-decomposes it
// in pixel units and spans +-3 sigma; the fragment shader evaluates alpha = min(0.99, o exp(-r^2/2)).
// Splats are depth-sorted back to front in a worker and blended with premultiplied alpha, which is
// the same compositing order as the reference rasterizer. Per-part state (tint, dimming) comes from a
// small data texture indexed by the part id stored with each splat.

import * as THREE from 'three';

export interface SplatData {
  count: number;
  positions: Float32Array; // 3n
  cov: Float32Array; // 6n: xx xy xz yy yz zz
  colors: Uint8Array; // 4n: rgb + opacity
  parts: Int32Array; // n
  bounds: { min: [number, number, number]; max: [number, number, number] };
  meta: Record<string, unknown>;
}

export function parseCwsplat(buf: ArrayBuffer): SplatData {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'CWS1') throw new Error('not a .cwsplat file');
  const hlen = dv.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hlen)));
  const base = 8 + hlen;
  const n = header.count as number;
  const at = (name: string) => base + header.attributes[name].offset;
  return {
    count: n,
    positions: new Float32Array(buf.slice(at('position'), at('position') + n * 12)),
    cov: new Float32Array(buf.slice(at('covariance'), at('covariance') + n * 24)),
    colors: new Uint8Array(buf.slice(at('color'), at('color') + n * 4)),
    parts: new Int32Array(buf.slice(at('part'), at('part') + n * 4)),
    bounds: header.bounds,
    meta: header.meta ?? {},
  };
}

const VERT = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uCenter;
uniform sampler2D uCovA;
uniform sampler2D uCovB;
uniform sampler2D uColor;
uniform sampler2D uPartState;
uniform int uTexWidth;
uniform int uParts;
uniform vec2 uViewport;
uniform float uDim;
uniform float uHasHighlight;
uniform float uOpacity;
attribute float splatIndex;
varying vec4 vColor;
varying vec2 vPos;

ivec2 tc(int i) { return ivec2(i % uTexWidth, i / uTexWidth); }

void main() {
  int idx = int(splatIndex + 0.5);
  vec4 c = texelFetch(uCenter, tc(idx), 0);
  vec4 cam = modelViewMatrix * vec4(c.xyz, 1.0);
  vec4 clip = projectionMatrix * cam;
  if (clip.w <= 0.0 || abs(clip.x) > 1.3 * clip.w || abs(clip.y) > 1.3 * clip.w) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec4 a = texelFetch(uCovA, tc(idx), 0);
  vec4 b = texelFetch(uCovB, tc(idx), 0);
  mat3 S = mat3(a.x, a.y, a.z, a.y, a.w, b.x, a.z, b.x, b.y);
  mat3 W = mat3(modelViewMatrix);
  float z = -cam.z;
  float fx = projectionMatrix[0][0] * uViewport.x * 0.5;
  float fy = projectionMatrix[1][1] * uViewport.y * 0.5;
  // d(pixel)/d(view xyz); third column carries the perspective term (three.js looks down -z)
  mat3 J = mat3(fx / z, 0.0, 0.0, 0.0, fy / z, 0.0, fx * cam.x / (z * z), fy * cam.y / (z * z), 0.0);
  mat3 T = J * W;
  mat3 C = T * S * transpose(T);
  float ca = C[0][0] + 0.3;
  float cb = C[0][1];
  float cc = C[1][1] + 0.3;
  float mid = 0.5 * (ca + cc);
  float rad = length(vec2(0.5 * (ca - cc), cb));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.1);
  vec2 dir = abs(cb) < 1e-8 ? (ca >= cc ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(cb, l1 - ca));
  vec2 major = min(sqrt(l1), 2048.0) * dir;
  vec2 minor = min(sqrt(l2), 2048.0) * vec2(-dir.y, dir.x); // right-handed with major: quads wind counter-clockwise
  vPos = position.xy * 3.0;
  vec2 offset = vPos.x * major + vPos.y * minor;
  vec2 ndc = clip.xy / clip.w + offset * 2.0 / uViewport;
  gl_Position = vec4(ndc, clip.z / clip.w, 1.0);

  vec4 col = texelFetch(uColor, tc(idx), 0);
  int pid = int(c.w + 0.5) - 1;
  float alphaScale = uOpacity;
  if (pid >= 0 && pid < uParts) {
    vec4 ps = texelFetch(uPartState, ivec2(pid, 0), 0);
    col.rgb = mix(col.rgb, ps.rgb, ps.a);
    if (uHasHighlight > 0.5 && ps.a <= 0.0) alphaScale *= (1.0 - uDim);
  } else if (uHasHighlight > 0.5) {
    alphaScale *= (1.0 - uDim);
  }
  vColor = vec4(col.rgb, col.a * alphaScale);
}
`;

const FRAG = /* glsl */ `
precision highp float;
varying vec4 vColor;
varying vec2 vPos;
void main() {
  float r2 = dot(vPos, vPos);
  if (r2 > 9.0) discard;
  float alpha = min(0.99, vColor.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) discard;
  gl_FragColor = vec4(vColor.rgb * alpha, alpha);
}
`;

function floatTexture(data: Float32Array, width: number, height: number): THREE.DataTexture {
  const t = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

export interface PickResult {
  index: number;
  part: number;
  point: THREE.Vector3; // local (object) frame
  distance: number;
}

export class SplatMesh extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial> {
  readonly data: SplatData;
  readonly nParts: number;
  private partState: Float32Array;
  private partTex: THREE.DataTexture;
  private worker: Worker | null = null;
  private sortPending = false;
  private lastSortView = new THREE.Matrix4();
  private sortId = 0;
  private radius: Float32Array;
  private partOf: Int32Array;

  constructor(data: SplatData, aliases: Record<string, number> = {}) {
    const n = data.count;
    const W = 2048;
    const H = Math.max(1, Math.ceil(n / W));
    const center = new Float32Array(W * H * 4);
    const covA = new Float32Array(W * H * 4);
    const covB = new Float32Array(W * H * 4);
    const color = new Uint8Array(W * H * 4);
    const partOf = new Int32Array(n);
    let maxPart = -1;
    const resolve = (p: number) => {
      let id = p;
      for (let i = 0; i < 16 && aliases[String(id)] !== undefined; i++) id = aliases[String(id)];
      return id;
    };
    for (let i = 0; i < n; i++) {
      const p = data.parts[i] >= 0 ? resolve(data.parts[i]) : -1;
      partOf[i] = p;
      maxPart = Math.max(maxPart, p);
      center.set([data.positions[3 * i], data.positions[3 * i + 1], data.positions[3 * i + 2], p + 1], 4 * i);
      covA.set([data.cov[6 * i], data.cov[6 * i + 1], data.cov[6 * i + 2], data.cov[6 * i + 3]], 4 * i);
      covB.set([data.cov[6 * i + 4], data.cov[6 * i + 5], 0, 0], 4 * i);
      color.set(data.colors.subarray(4 * i, 4 * i + 4), 4 * i);
    }
    const colorTex = new THREE.DataTexture(color, W, H, THREE.RGBAFormat, THREE.UnsignedByteType);
    colorTex.minFilter = colorTex.magFilter = THREE.NearestFilter;
    colorTex.generateMipmaps = false;
    colorTex.needsUpdate = true;
    const nParts = Math.max(1, maxPart + 1);
    const partState = new Float32Array(nParts * 4);
    const partTex = floatTexture(partState, nParts, 1);

    const geom = new THREE.InstancedBufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    geom.setIndex([0, 1, 2, 0, 2, 3]);
    const order = new Float32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    const attr = new THREE.InstancedBufferAttribute(order, 1);
    attr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('splatIndex', attr);
    geom.instanceCount = n;

    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        uCenter: { value: floatTexture(center, W, H) },
        uCovA: { value: floatTexture(covA, W, H) },
        uCovB: { value: floatTexture(covB, W, H) },
        uColor: { value: colorTex },
        uPartState: { value: partTex },
        uTexWidth: { value: W },
        uParts: { value: nParts },
        uViewport: { value: new THREE.Vector2(1, 1) },
        uDim: { value: 0.0 },
        uHasHighlight: { value: 0.0 },
        uOpacity: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide, // never cull a splat quad, whatever its screen-space winding
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      premultipliedAlpha: true,
    });
    super(geom, mat);
    this.data = data;
    this.nParts = nParts;
    this.partState = partState;
    this.partTex = partTex;
    this.partOf = partOf;
    this.frustumCulled = false;
    this.radius = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const m = Math.max(data.cov[6 * i], data.cov[6 * i + 3], data.cov[6 * i + 5]);
      this.radius[i] = 2 * Math.sqrt(Math.max(m, 1e-12));
    }
    this.onBeforeRender = (renderer, _scene, camera) => {
      const vp = (camera as THREE.Camera & { viewport?: THREE.Vector4 }).viewport;
      const rt = renderer.getRenderTarget();
      if (vp) mat.uniforms.uViewport.value.set(vp.z, vp.w); // per-eye viewport in XR
      else if (rt) mat.uniforms.uViewport.value.set(rt.width, rt.height); // offscreen capture
      else mat.uniforms.uViewport.value.copy(renderer.getDrawingBufferSize(new THREE.Vector2()));
    };
    this.startWorker();
  }

  private startWorker(): void {
    if (typeof Worker === 'undefined') return;
    try {
      this.worker = new Worker(new URL('./sortWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      this.worker = null;
      return;
    }
    this.worker.postMessage({ type: 'init', positions: this.data.positions.slice() });
    this.worker.onmessage = (e: MessageEvent<{ type: string; order: Float32Array; id: number }>) => {
      if (e.data.type !== 'sorted') return;
      const attr = this.geometry.getAttribute('splatIndex') as THREE.InstancedBufferAttribute;
      (attr.array as Float32Array).set(e.data.order);
      attr.needsUpdate = true;
      this.sortPending = false;
    };
  }

  /** Request a re-sort for the camera's current view (cheap to call every frame). */
  updateSort(camera: THREE.Camera, force = false): void {
    if (!this.worker || this.sortPending) return;
    this.updateMatrixWorld();
    const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    const a = mv.elements;
    const b = this.lastSortView.elements;
    let diff = 0;
    for (const i of [2, 6, 10, 14]) diff += Math.abs(a[i] - b[i]);
    if (!force && diff < 1e-3) return;
    this.lastSortView.copy(mv);
    this.sortPending = true;
    this.worker.postMessage({ type: 'sort', view: new Float32Array(mv.elements), id: ++this.sortId });
  }

  /** Synchronous sort (used by tests and when no worker is available). */
  async sortNow(camera: THREE.Camera): Promise<void> {
    const { sortIndices } = await import('./sortWorker');
    this.updateMatrixWorld();
    const mv = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    const order = sortIndices(this.data.positions, this.data.count, new Float32Array(mv.elements));
    const attr = this.geometry.getAttribute('splatIndex') as THREE.InstancedBufferAttribute;
    (attr.array as Float32Array).set(order);
    attr.needsUpdate = true;
  }

  setPartTint(pid: number, color: THREE.ColorRepresentation | null, strength = 0.65): void {
    if (pid < 0 || pid >= this.nParts) return;
    const c = new THREE.Color(color ?? 0xffffff);
    this.partState.set([c.r, c.g, c.b, color === null ? 0 : strength], pid * 4);
    this.partTex.needsUpdate = true;
    this.refreshHighlightFlag();
  }

  clearTints(): void {
    this.partState.fill(0);
    this.partTex.needsUpdate = true;
    this.refreshHighlightFlag();
  }

  /** Fade every part that is not tinted (0 = no fading, 1 = invisible). */
  setDimOthers(amount: number): void {
    this.material.uniforms.uDim.value = amount;
    this.refreshHighlightFlag();
  }

  setOpacity(o: number): void {
    this.material.uniforms.uOpacity.value = o;
  }

  private refreshHighlightFlag(): void {
    let any = false;
    for (let i = 3; i < this.partState.length; i += 4) if (this.partState[i] > 0) any = true;
    this.material.uniforms.uHasHighlight.value = any && this.material.uniforms.uDim.value > 0 ? 1 : 0;
  }

  /** CPU pick along a world-space ray: the front-most opaque splat whose footprint the ray passes. */
  pick(rayWorld: THREE.Ray, opts: { minOpacity?: number; scale?: number } = {}): PickResult | null {
    const inv = new THREE.Matrix4().copy(this.matrixWorld).invert();
    const ray = rayWorld.clone().applyMatrix4(inv);
    const o = ray.origin;
    const d = ray.direction.normalize();
    const minOp = (opts.minOpacity ?? 0.3) * 255;
    const s = opts.scale ?? 1.5;
    const P = this.data.positions;
    let best = -1;
    let bestT = Infinity;
    for (let i = 0; i < this.data.count; i++) {
      if (this.data.colors[4 * i + 3] < minOp) continue;
      const vx = P[3 * i] - o.x;
      const vy = P[3 * i + 1] - o.y;
      const vz = P[3 * i + 2] - o.z;
      const t = vx * d.x + vy * d.y + vz * d.z;
      if (t <= 0 || t >= bestT) continue;
      const perp2 = vx * vx + vy * vy + vz * vz - t * t;
      const r = this.radius[i] * s;
      if (perp2 < r * r) {
        best = i;
        bestT = t;
      }
    }
    if (best < 0) return null;
    const point = new THREE.Vector3(P[3 * best], P[3 * best + 1], P[3 * best + 2]);
    return { index: best, part: this.partOf[best], point, distance: bestT };
  }

  dispose(): void {
    this.worker?.terminate();
    this.geometry.dispose();
    for (const u of Object.values(this.material.uniforms)) {
      if (u.value instanceof THREE.Texture) u.value.dispose();
    }
    this.material.dispose();
  }
}

export async function loadSplat(url: string, aliases: Record<string, number> = {}): Promise<SplatMesh> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`GET ${url}: ${res.status}`);
  return new SplatMesh(parseCwsplat(await res.arrayBuffer()), aliases);
}
