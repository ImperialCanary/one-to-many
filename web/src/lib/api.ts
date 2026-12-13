// REST + WebSocket client for the cwar server.

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(`${method} ${path}: ${res.status} ${detail}`);
  }
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string) => req<T>('GET', path),
  post: <T>(path: string, body?: unknown) => req<T>('POST', path, body ?? {}),
  put: <T>(path: string, body: unknown) => req<T>('PUT', path, body),
  patch: <T>(path: string, body: unknown) => req<T>('PATCH', path, body),
  async bytes(path: string): Promise<ArrayBuffer> {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`GET ${path}: ${res.status}`);
    return res.arrayBuffer();
  },
};

export type Role = 'runtime' | 'console' | 'questionnaire' | 'author';
export type Message = { type: string; [k: string]: unknown };

/** A session channel: reconnecting WebSocket with an outbox while disconnected. */
export class Channel {
  private ws: WebSocket | null = null;
  private outbox: string[] = [];
  private closed = false;
  private retry = 500;
  connected = false;
  onMessage: (m: Message) => void = () => {};
  onStatus: (connected: boolean) => void = () => {};

  constructor(
    readonly session: string,
    readonly role: Role,
  ) {
    this.open();
  }

  private url(): string {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    return `${proto}://${location.host}/ws/${encodeURIComponent(this.session)}?role=${this.role}`;
  }

  private open(): void {
    if (this.closed) return;
    const ws = new WebSocket(this.url());
    this.ws = ws;
    ws.onopen = () => {
      this.connected = true;
      this.retry = 500;
      this.onStatus(true);
      for (const m of this.outbox.splice(0)) ws.send(m);
    };
    ws.onmessage = (e) => {
      try {
        this.onMessage(JSON.parse(e.data as string) as Message);
      } catch {
        /* ignore malformed */
      }
    };
    ws.onclose = () => {
      this.connected = false;
      this.onStatus(false);
      if (!this.closed) setTimeout(() => this.open(), (this.retry = Math.min(this.retry * 2, 8000)));
    };
  }

  send(msg: Message): void {
    const s = JSON.stringify(msg);
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(s);
    else this.outbox.push(s);
  }

  close(): void {
    this.closed = true;
    this.ws?.close();
  }
}

export function params(): URLSearchParams {
  return new URLSearchParams(location.search);
}
