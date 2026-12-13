// Event logging: batched HTTP posts to /api/sessions/<id>/events (the server persists and relays them
// to the console over the session WebSocket). Failed batches stay queued and are retried.

import type { TelemetryEvent } from './types';

export interface Sink {
  post(events: TelemetryEvent[]): Promise<void>;
}

export class HttpSink implements Sink {
  constructor(private session: string) {}
  async post(events: TelemetryEvent[]): Promise<void> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(this.session)}/events`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ events }),
      keepalive: true,
    });
    if (!res.ok) throw new Error(`events: ${res.status}`);
  }
}

export class Telemetry {
  private queue: TelemetryEvent[] = [];
  private inflight = false;
  private lastPose = 0;
  private timer: ReturnType<typeof setInterval> | null = null;
  listeners: ((e: TelemetryEvent) => void)[] = [];

  constructor(
    private sink: Sink | null,
    readonly src: string,
    readonly poseHz = 10,
    flushMs = 1000,
    private now: () => number = () => Date.now(),
  ) {
    if (sink && flushMs > 0) this.timer = setInterval(() => void this.flush(), flushMs);
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', () => void this.flush());
    }
  }

  log(type: string, fields: Record<string, unknown> = {}): TelemetryEvent {
    const e: TelemetryEvent = { t: this.now(), src: this.src, type, ...fields };
    this.queue.push(e);
    for (const l of this.listeners) l(e);
    return e;
  }

  /** Head (and fingertip) pose, rate-limited to poseHz. */
  pose(head: number[], left?: number[] | null, right?: number[] | null): void {
    const t = this.now();
    if (t - this.lastPose < 1000 / this.poseHz) return;
    this.lastPose = t;
    this.log('pose', { head: head.map((x) => +x.toFixed(4)), left: left ?? null, right: right ?? null });
  }

  pending(): number {
    return this.queue.length;
  }

  async flush(): Promise<void> {
    if (!this.sink || this.inflight || this.queue.length === 0) return;
    this.inflight = true;
    const batch = this.queue.splice(0, 500);
    try {
      await this.sink.post(batch);
    } catch {
      this.queue.unshift(...batch);
    } finally {
      this.inflight = false;
    }
  }

  dispose(): void {
    if (this.timer) clearInterval(this.timer);
  }
}
