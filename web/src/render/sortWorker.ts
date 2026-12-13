// Depth sort for splats (back to front) in a worker: 16-bit counting sort on view-space depth.

let positions: Float32Array | null = null;
let count = 0;

export interface SortRequest {
  type: 'init' | 'sort';
  positions?: Float32Array;
  view?: Float32Array; // column-major 4x4 model-view matrix
  id?: number;
}

export function sortIndices(pos: Float32Array, n: number, m: Float32Array): Float32Array {
  // view-space z = row 2 of the model-view matrix (column-major: m[2], m[6], m[10], m[14])
  const depth = new Float32Array(n);
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const z = m[2] * pos[3 * i] + m[6] * pos[3 * i + 1] + m[10] * pos[3 * i + 2] + m[14];
    depth[i] = z;
    if (z < min) min = z;
    if (z > max) max = z;
  }
  const BUCKETS = 65536;
  const range = max - min || 1;
  const keys = new Uint16Array(n);
  const counts = new Uint32Array(BUCKETS);
  for (let i = 0; i < n; i++) {
    // farther splats have more negative z in three.js view space: key 0 = farthest, drawn first
    const k = Math.min(BUCKETS - 1, Math.floor(((depth[i] - min) / range) * (BUCKETS - 1)));
    keys[i] = k;
    counts[k]++;
  }
  const starts = new Uint32Array(BUCKETS);
  for (let k = 1; k < BUCKETS; k++) starts[k] = starts[k - 1] + counts[k - 1];
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[starts[keys[i]]++] = i;
  return out;
}

const ctx = globalThis as unknown as {
  onmessage: ((e: MessageEvent<SortRequest>) => void) | null;
  postMessage: (msg: unknown, transfer?: Transferable[]) => void;
};

// Only install the message handler inside a worker (the module is also imported by tests and the main thread).
if (typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== 'undefined') {
  ctx.onmessage = (e: MessageEvent<SortRequest>) => {
    const msg = e.data;
    if (msg.type === 'init' && msg.positions) {
      positions = msg.positions;
      count = positions.length / 3;
    } else if (msg.type === 'sort' && positions && msg.view) {
      const order = sortIndices(positions, count, msg.view);
      ctx.postMessage({ type: 'sorted', order, id: msg.id }, [order.buffer]);
    }
  };
}
