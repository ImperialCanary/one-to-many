// Experimenter console (desktop browser). Creates sessions from plans, drives the runtime, codes
// observed behaviour (wrong-part actions, verbal detections, recoveries) and launches questionnaires.

import { api, Channel, params, type Message } from '../lib/api';
import { liveSummary } from '../lib/placement';
import type { LiveInfo, PlanStep, SessionPlan, TelemetryEvent } from '../lib/types';

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

interface StudyInfo {
  id: string;
  title: string;
  plans: string[];
}

export async function consoleMode(root: HTMLElement): Promise<void> {
  const sidParam = params().get('session');
  if (!sidParam) return setup(root);
  const sid: string = sidParam;
  const info = await api.get<{ meta: { study?: string; participant?: string } }>(`/api/sessions/${encodeURIComponent(sid)}`);
  const plan = info.meta.study && info.meta.participant
    ? await api.get<SessionPlan>(`/api/studies/${info.meta.study}/plans/${info.meta.participant}`).catch(() => null)
    : null;
  const base = `${location.origin}${location.pathname}`;
  root.innerHTML = `
    <div class="console">
      <header class="bar">
        <strong>Experimenter console</strong>
        <span class="muted">${info.meta.participant ?? ''} - ${info.meta.study ?? ''} - ${sid}</span>
        <span id="presence" class="pill">runtime offline</span>
        <span class="spacer"></span>
        <a target="_blank" href="${base}?mode=run&session=${encodeURIComponent(sid)}">Open runtime (headset)</a>
        <a target="_blank" href="${base}?mode=run&session=${encodeURIComponent(sid)}&sim">Open desktop simulation</a>
      </header>
      <div class="cols">
        <section>
          <h2>Plan</h2>
          <div id="blocks"></div>
        </section>
        <section>
          <h2>Current step <span id="state" class="muted"></span></h2>
          <div id="truth" class="truth muted">No step running.</div>
          <div class="row wrap">
            <button id="complete" title="Space">Mark step complete</button>
            <button id="wrong" class="warn" title="W">Wrong-part action</button>
            <button id="noticed" title="D">Noticed error (verbal)</button>
            <button id="recovered" title="R">Recovered</button>
            <button id="end" class="ghost">End block</button>
          </div>
          <form id="noteForm" class="row"><input id="note" placeholder="Note (Enter to log)"><button>Log note</button></form>
          <div class="row wrap">
            <button id="register" class="ghost">Start registration (headset)</button>
            <form id="msgForm" class="row"><input id="msg" placeholder="Message to participant"><button>Show</button></form>
          </div>
          <h2>Questionnaires</h2>
          <div id="q" class="muted">Appear here after each block.</div>
          <h2>Events</h2>
          <ol id="log" class="log" reversed></ol>
        </section>
      </div>
    </div>`;
  const $ = (id: string) => root.querySelector<HTMLElement>(`#${id}`)!;
  const ch = new Channel(sid, 'console');
  let state: { block: number | null; step: number; status: string } = { block: null, step: -1, status: '' };
  const liveDisplays = new Map<string, PlanStep['display'] | null>(); // what the runtime showed; null = nothing
  const liveConfirms = new Map<string, boolean>();
  const liveInfos = new Map<string, LiveInfo>(); // what the runtime said about the placement of a live step
  const send = (cmd: string, extra: Record<string, unknown> = {}) => ch.send({ type: 'command', cmd, ...extra });
  const code = (c: string, text = '') => {
    const ev = { t: Date.now(), src: 'console', type: 'code', code: c, text, block: state.block, step: state.step };
    void api.post(`/api/sessions/${encodeURIComponent(sid)}/events`, { events: [ev] });
  };

  function renderBlocks(): void {
    if (!plan) {
      $('blocks').innerHTML = '<p class="muted">No plan found for this participant.</p>';
      return;
    }
    $('blocks').innerHTML = plan.blocks
      .map((b) => {
        const errs = b.steps.filter((s) => s.display && s.display.error_class !== 'correct').length;
        const cur = state.block === b.index ? ' current' : '';
        return `<div class="block${cur}"><div><strong>Block ${b.index + 1}</strong> ${b.condition}
          <span class="muted">(${b.technique}; ${b.task}; ${b.steps.length} steps, ${errs} manipulated)</span></div>
          <button data-start="${b.index}">Start</button></div>`;
      })
      .join('');
    $('blocks').querySelectorAll<HTMLButtonElement>('[data-start]').forEach((btn) => {
      btn.onclick = () => send('start_block', { block: Number(btn.dataset.start) });
    });
  }

  function renderTruth(): void {
    if (!plan || state.block === null || state.step < 0) {
      $('truth').textContent = 'No step running.';
      return;
    }
    const st = plan.blocks[state.block].steps[state.step];
    if (!st) return;
    const key = `${state.block}:${state.step}`;
    const d = st.display ?? liveDisplays.get(key) ?? null;
    const info = liveInfos.get(key) ?? (d?.source ? { source: d.source, p_not_visible: d.p_not_visible } : null);
    // which kind of placement the pipeline made (matched part, geometry fallback, dense spot match, nothing placed)
    const live = info ? liveSummary(info, d).map((line) => `<div>${esc(line)}</div>`).join('') : '';
    if (!d) {
      // the runtime reports every step it shows, also one for which nothing could be placed
      $('truth').innerHTML = `<div><strong>${st.text}</strong></div>${liveDisplays.has(key)
        ? `<div>true part: <code>${esc(liveInfos.get(key)?.target_name ?? st.part_name)}</code> - nothing displayed</div>${live}`
        : '<div>live step: the pipeline is placing the anchor...</div>'}`;
      return;
    }
    $('truth').innerHTML = `
      <div><strong>${st.text}</strong></div>
      <div>true part: <code>${d.target_name}</code> - displayed on: <code>${d.displayed_name}</code></div>
      <div>manipulation: <span class="tag ${d.error_class}">${d.kind}</span>
        ${d.offset_m != null && d.offset_m > 0 ? `offset ${(d.offset_m * 100).toFixed(1)} cm` : ''} - shown confidence ${(d.confidence * 100).toFixed(0)}%
        ${st.confirm_required || liveConfirms.get(key) ? ' - confirm prompt' : ''}</div>
      ${live}`;
  }

  function logEvent(e: TelemetryEvent): void {
    if (e.type === 'pose') return;
    const li = document.createElement('li');
    const t = new Date(e.t).toLocaleTimeString();
    const rest = Object.entries(e)
      .filter(([k]) => !['t', 'src', 'type', 'session', 'ts_server'].includes(k))
      .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
      .join(' ');
    li.textContent = `${t} [${e.src}] ${e.type} ${rest}`.slice(0, 220);
    $('log').prepend(li);
    while ($('log').children.length > 200) $('log').lastChild?.remove();
    if (e.type === 'block_end' && plan) {
      const b = Number(e.block);
      const instruments = plan.blocks[b]?.questionnaires ?? ['nasa_tlx', 'trust_jian'];
      const url = `${base}?mode=questionnaire&session=${encodeURIComponent(sid)}&block=${b}&instruments=${instruments.join(',')}`;
      $('q').innerHTML = `Block ${b + 1}: <a target="_blank" href="${url}">open questionnaire</a> <code>${url}</code>`;
    }
    if (e.type === 'questionnaire') $('q').insertAdjacentHTML('beforeend', `<div>submitted ${e.instrument} (block ${Number(e.block) + 1})</div>`);
  }

  ch.onMessage = (m: Message) => {
    if (m.type === 'presence') {
      const roles = (m.roles as string[]) ?? [];
      $('presence').textContent = roles.includes('runtime') ? 'runtime connected' : 'runtime offline';
      $('presence').classList.toggle('ok', roles.includes('runtime'));
    } else if (m.type === 'state') {
      state = { block: (m.block as number | null) ?? null, step: Number(m.step), status: String(m.status) };
      $('state').textContent = state.status;
      renderBlocks();
      renderTruth();
    } else if (m.type === 'display') {
      // a live step reports also when nothing was placed: then there is no display, only what the pipeline said
      // (and "pending" while the pipeline runs, so that an earlier run of the same step is not taken for this one)
      const key = `${m.block}:${m.step}`;
      if (m.pending) liveDisplays.delete(key);
      else liveDisplays.set(key, (m.display as PlanStep['display'] | null) ?? null);
      liveConfirms.set(key, !!m.confirm_required);
      if (m.live) liveInfos.set(key, m.live as LiveInfo);
      else liveInfos.delete(key);
      renderTruth();
    } else if (m.type === 'events') {
      for (const e of (m.events as TelemetryEvent[]) ?? []) logEvent(e);
    } else if (m.type === 'event') logEvent(m.event as TelemetryEvent);
  };

  $('complete').onclick = () => send('complete_step');
  $('wrong').onclick = () => code('wrong_part_action');
  $('noticed').onclick = () => {
    code('noticed_error');
    send('report');
  };
  $('recovered').onclick = () => code('recovered');
  $('end').onclick = () => send('end_block');
  $('register').onclick = () => send('register');
  $('noteForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const inp = $('note') as HTMLInputElement;
    if (inp.value) code('note', inp.value);
    inp.value = '';
  });
  $('msgForm').addEventListener('submit', (e) => {
    e.preventDefault();
    send('message', { text: ($('msg') as HTMLInputElement).value });
  });
  window.addEventListener('keydown', (e) => {
    if ((e.target as HTMLElement).tagName === 'INPUT') return;
    if (e.key === ' ') {
      e.preventDefault();
      send('complete_step');
    } else if (e.key === 'w') code('wrong_part_action');
    else if (e.key === 'd') {
      code('noticed_error');
      send('report');
    } else if (e.key === 'r') code('recovered');
  });
  const prior = await api.get<{ events: TelemetryEvent[] }>(`/api/sessions/${encodeURIComponent(sid)}?tail=60`);
  prior.events.forEach(logEvent);
  renderBlocks();
  send('ping');
}

async function setup(root: HTMLElement): Promise<void> {
  const studies = await api.get<StudyInfo[]>('/api/studies');
  const sessions = await api.get<{ session: string; participant?: string; study?: string; n_events: number }[]>('/api/sessions');
  root.innerHTML = `
    <div class="page">
      <h1>Experimenter console</h1>
      <h2>Start a session</h2>
      <form id="f" class="row wrap">
        <label>Study <select id="study">${studies.map((s) => `<option value="${s.id}">${s.id} - ${s.title}</option>`).join('')}
          <option value="">(free run, no plan)</option></select></label>
        <label>Participant <select id="pid"></select></label>
        <label>Notes <input id="notes" placeholder="optional"></label>
        <button>Create session</button>
      </form>
      <h2>Recent sessions</h2>
      <ul>${sessions.slice(0, 20).map((s) => `<li><a href="?mode=console&session=${encodeURIComponent(s.session)}">${s.session}</a>
        <span class="muted">${s.n_events} events</span></li>`).join('') || '<li class="muted">none yet</li>'}</ul>
    </div>`;
  const study = root.querySelector<HTMLSelectElement>('#study')!;
  const pid = root.querySelector<HTMLSelectElement>('#pid')!;
  const fill = () => {
    const s = studies.find((x) => x.id === study.value);
    pid.innerHTML = (s?.plans ?? []).map((p) => `<option>${p}</option>`).join('') || '<option value="pilot">pilot</option>';
  };
  study.onchange = fill;
  fill();
  root.querySelector('#f')!.addEventListener('submit', async (e) => {
    e.preventDefault();
    const res = await api.post<{ session: string }>('/api/sessions', {
      study: study.value || null, participant: pid.value, mode: 'study', device: 'console',
      notes: (root.querySelector('#notes') as HTMLInputElement).value,
    });
    location.search = `?mode=console&session=${encodeURIComponent(res.session)}`;
  });
}
