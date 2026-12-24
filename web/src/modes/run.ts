// Participant runtime: Quest 3 passthrough AR (or desktop simulation with a virtual stand-in object).
// Driven by the experimenter console over the session channel; logs every study event.

import * as THREE from 'three';
import { api, Channel, params, type Message } from '../lib/api';
import { PartIndex } from '../lib/partmap';
import { targetLabel, transferMethod } from '../lib/placement';
import { HttpSink, Telemetry } from '../lib/telemetry';
import type { Display, Guidance, LiveInfo, PlanBlock, PlanStep, SessionPlan, WebPartMap } from '../lib/types';
import { captureSimFrame, captureXRFrame, liveDisplay, rayToPart, requestTransfer, type Frame } from '../live';
import { Panel3D } from '../render/panel';
import { ReferenceView } from '../render/referenceView';
import { loadSplat, type SplatMesh } from '../render/splat';
import { TechniqueLayer } from '../techniques';
import { XRApp } from '../xr/app';
import { Registration } from '../xr/registration';

interface SessionInfo {
  meta: { session: string; study?: string; participant?: string };
}

export async function runMode(root: HTMLElement): Promise<void> {
  const sp = params();
  const session = sp.get('session');
  if (!session) return joinForm(root);
  const info = await api.get<SessionInfo>(`/api/sessions/${encodeURIComponent(session)}`);
  const plan = info.meta.study && info.meta.participant
    ? await api.get<SessionPlan>(`/api/studies/${info.meta.study}/plans/${info.meta.participant}`).catch(() => null)
    : null;
  const forceSim = sp.has('sim');

  root.innerHTML = `
    <div class="runtime">
      <header class="bar">
        <strong>Participant runtime</strong>
        <span class="muted" id="who"></span>
        <span id="status" class="pill">waiting for the experimenter</span>
        <span id="xr"></span>
        <span class="spacer"></span>
        <button id="done" title="N">Done</button>
        <button id="problem" class="warn" title="P">Something's wrong</button>
      </header>
      <div id="stage" class="stage"></div>
      <div id="overlay" class="overlay hidden"></div>
    </div>`;
  const $ = (id: string) => root.querySelector<HTMLElement>(`#${id}`)!;
  $('who').textContent = `${info.meta.participant ?? ''} ${info.meta.study ?? ''} - ${session}`;
  const app = new XRApp($('stage'), { background: 0x23262d });
  await app.addXRButtons($('xr'), { optional: ['hand-tracking', 'anchors', 'hit-test', 'camera-access'] });
  const tel = new Telemetry(new HttpSink(session), 'runtime');
  const channel = new Channel(session, 'runtime');
  const debug = { standIn: () => standIn, capture: () => (standIn ? captureSimFrame(app, standIn) : null), layer: () => layer };
  (window as unknown as { cw: unknown }).cw = { app, tel, channel, debug };

  tel.log('session_start', {
    participant: info.meta.participant, study: info.meta.study, plan: info.meta.participant,
    device: navigator.userAgent, mode: forceSim ? 'desktop-sim' : 'xr-capable',
  });

  let block: PlanBlock | null = null;
  let stepIdx = -1;
  let parts: PartIndex | null = null;
  let layer: TechniqueLayer | null = null;
  let standIn: SplatMesh | null = null;
  let refView: ReferenceView | null = null;
  let registration: Registration | null = null;
  let status = 'idle';
  let pendingCapture: ((f: Frame | null) => void) | null = null;
  let showing = 0; // counts the steps shown, so that a live placement that arrives late is recognised
  const cache = new Map<string, unknown>();
  const fetchOnce = async <T>(url: string, f: () => Promise<T>): Promise<T> => {
    if (!cache.has(url)) cache.set(url, await f());
    return cache.get(url) as T;
  };

  const setStatus = (s: string) => {
    status = s;
    $('status').textContent = s;
    channel.send({ type: 'state', block: block?.index ?? null, step: stepIdx, status: s, n_steps: block?.steps.length ?? 0 });
  };
  const message = (text: string | null) => {
    const o = $('overlay');
    o.classList.toggle('hidden', !text);
    o.textContent = text ?? '';
  };

  // in-headset Done / Problem panel, floating below the line of sight
  const handPanel = new Panel3D('', [
    { id: 'done', text: 'Done', color: '#1baf7a' },
    { id: 'problem', text: 'Problem', color: '#d55181' },
  ], 0.18);
  handPanel.visible = false;
  app.scene.add(handPanel);

  async function loadBlock(b: PlanBlock): Promise<void> {
    const [cat, inst] = b.target_instance.split('/');
    const web = await fetchOnce(`pm:${b.target_instance}`, () => api.get<WebPartMap>(`/api/instances/${cat}/${inst}/partmap`));
    parts = new PartIndex(web);
    if (!layer) layer = new TechniqueLayer(app.objectRoot, parts, tel);
    else layer.setParts(parts);
    layer.onPointingRequest = (t) => message(t);
    const simulate = forceSim || app.mode === 'desktop';
    if (simulate) {
      if (standIn) app.objectRoot.remove(standIn);
      standIn = await fetchOnce(`splat:${b.target_instance}`, () => loadSplat(`/api/instances/${cat}/${inst}/splat`, web.aliases ?? {}));
      app.objectRoot.add(standIn);
      app.setObjectTransform(new THREE.Matrix4());
      const c = parts.center();
      app.frameObject(new THREE.Vector3(...c), parts.size());
    }
    if (b.technique === 'reference' && b.reference_instance) {
      const [rc, ri] = b.reference_instance.split('/');
      const g = await fetchOnce(`g:${b.guidance}`, () => api.get<Guidance>(`/api/guidance/${b.guidance}`));
      const refPm = await fetchOnce(`pm:${b.reference_instance}`, () => api.get<WebPartMap>(`/api/instances/${rc}/${ri}/partmap`));
      const splat = await fetchOnce(`splat:${b.reference_instance}`, () => loadSplat(`/api/instances/${rc}/${ri}/splat`, refPm.aliases ?? {}));
      if (!refView || refView.splat !== splat) {
        if (refView) app.objectRoot.remove(refView);
        refView = new ReferenceView(splat, Math.min(0.35, Math.max(0.22, 0.4 * parts.size())));
        app.objectRoot.add(refView);
      }
      const { max, min } = web.bounds;
      refView.position.set(max[0] + 0.12 + 0.2 * parts.size(), min[1] + 0.05, (min[2] + max[2]) / 2);
      layer.refView = refView;
      layer.refAnchors = new Map(g.anchors.map((a) => [a.id, a]));
    } else {
      layer.refView = refView;
      if (refView) refView.visible = false;
    }
  }

  async function startBlock(i: number): Promise<void> {
    if (!plan) return;
    block = plan.blocks[i];
    showing++;
    setStatus(`loading block ${i + 1}`);
    await loadBlock(block);
    tel.log('block_start', { block: block.index, condition: block.condition, technique: block.technique, task: block.task });
    message(null);
    stepIdx = 0;
    void showStep();
  }

  /**
   * Live condition: the transfer pipeline places the anchor on this frame (Sections 5.3, 5.5). `note` is what
   * the participant is told when nothing can be shown; showStep puts it up after it has drawn the step, because
   * clearing the technique layer also clears the message overlay.
   */
  async function liveStep(st: PlanStep): Promise<{ step: PlanStep; extra: Partial<LiveInfo>; note: string | null }> {
    if (!block || !parts) return { step: st, extra: {}, note: null };
    const b = block;
    const index = parts;
    // ?transfer=parts|hybrid|dense on this page, else the plan block's transfer_method, else the server's default
    const method = transferMethod(b.transfer_method, sp.get('transfer'));
    setStatus(`block ${b.index + 1}, step ${stepIdx + 1}: placing the anchor (live pipeline)`);
    // the console forgets what an earlier run of this step showed: nothing is displayed while the pipeline runs
    channel.send({ type: 'display', block: b.index, step: st.index, pending: true });
    let frame: Frame | null = null;
    if (app.renderer.xr.isPresenting) {
      frame = await new Promise<Frame | null>((resolve) => (pendingCapture = resolve));
    } else if (standIn) {
      frame = await captureSimFrame(app, standIn);
    }
    if (!frame) {
      return { step: st, extra: { live: true, source: 'no-frame', method_requested: method },
        note: 'Live placement needs camera frames, which this device does not provide. Use the desktop simulation or a handheld device.' };
    }
    try {
      const o2w = app.objectRoot.matrixWorld.clone(); // the pose the frame was taken in, not the one after the wait
      const response = await requestTransfer(frame, b, o2w, method);
      const { display, extra, confirm_required, target_part, target_name } = liveDisplay(st, response, frame, index, o2w, b.technique, method);
      // the step is shown, asked about and logged with the part the server scored it against, which need not be the plan's
      return { step: { ...st, target_part, part_name: target_name, display: display as Display, confirm_required }, extra, note: null };
    } catch (e) {
      return { step: st, extra: { live: true, source: 'error', error: String(e), method_requested: method },
        note: `Live placement failed: ${String(e)}` };
    }
  }

  async function showStep(): Promise<void> {
    if (!block || !layer) return;
    const b = block;
    const shown = ++showing;
    let st = b.steps[stepIdx];
    let extra: Partial<LiveInfo> = {};
    let note: string | null = null;
    if (st.live && !st.display) {
      ({ step: st, extra, note } = await liveStep(st));
      // the step was completed, or its block ended or was started again, while the pipeline ran: the result is stale
      if (showing !== shown || block !== b) return;
    }
    const d = st.display;
    // logged before the step is drawn: the confirm technique logs its prompt (confirm_shown) while drawing, and
    // the analysis counts only what follows the step_start of a step (python/cwar/study/process.py)
    tel.log('step_start', {
      block: b.index, step: st.index, step_id: st.step_id, target_part: st.target_part,
      displayed_part: d?.displayed_part ?? -1, kind: d?.kind ?? 'live', error_class: d?.error_class ?? 'missing',
      semantic_kind: d?.semantic_kind ?? null, confidence: d?.confidence ?? 0, confirm_required: st.confirm_required,
      offset_m: d?.offset_m ?? null, ...(st.scored === undefined ? {} : { scored: st.scored }), ...extra,
    });
    if (d) layer.show(st, b);
    else {
      // nothing to draw (the pipeline placed nothing, the request failed, or a baked plan has no display for the
      // step): the participant is told so, after clear(), which hides the overlay along with the layer
      layer.clear();
      message(note ?? `The system could not place this step. ${st.text} (find the ${targetLabel(layer.partIndex, st.target_part, st.part_name)} yourself)`);
    }
    // for the console's truth panel: a live step also says what kind of placement it is, also when nothing was placed
    channel.send({ type: 'display', block: b.index, step: st.index, display: d ?? null, confirm_required: !!st.confirm_required,
      ...(extra.live ? { source: extra.source, live: extra } : {}) });
    setStatus(`block ${b.index + 1}, step ${stepIdx + 1}/${b.steps.length}`);
  }

  function completeStep(by: 'participant' | 'experimenter'): void {
    if (!block || stepIdx < 0) return;
    const st = block.steps[stepIdx];
    tel.log('step_end', { block: block.index, step: st.index, by });
    message(null);
    if (stepIdx + 1 < block.steps.length) {
      stepIdx++;
      void showStep();
    } else endBlock();
  }

  function endBlock(): void {
    if (!block) return;
    tel.log('block_end', { block: block.index });
    showing++;
    layer?.clear();
    message('Block finished. Please take off the headset for a short questionnaire.');
    setStatus(`block ${block.index + 1} done`);
    stepIdx = -1;
    void tel.flush();
  }

  function report(source: 'participant' | 'experimenter'): void {
    if (stepIdx < 0) return;
    tel.log('report', { source, block: block?.index, step: stepIdx });
  }

  channel.onMessage = (m: Message) => {
    if (m.type !== 'command') return;
    const cmd = m.cmd as string;
    if (cmd === 'start_block') void startBlock(Number(m.block));
    else if (cmd === 'complete_step') completeStep('experimenter');
    else if (cmd === 'report') report('experimenter');
    else if (cmd === 'end_block') endBlock();
    else if (cmd === 'message') message((m.text as string) || null);
    else if (cmd === 'register' && parts?.web.landmarks?.length) {
      registration = new Registration(app, parts.web.landmarks, (r) => {
        tel.log('registration', { transform: r.matrix, rms: r.rms, n_landmarks: r.n, residuals: r.residuals });
        setStatus(`registered (RMS ${(r.rms * 1000).toFixed(1)} mm)`);
      });
      registration.start();
    } else if (cmd === 'ping') channel.send({ type: 'pong', status });
  };
  channel.onStatus = (ok) => document.body.classList.toggle('offline', !ok);

  $('done').onclick = () => completeStep('participant');
  $('problem').onclick = () => report('participant');
  window.addEventListener('keydown', (e) => {
    if ((e.target as HTMLElement).tagName === 'INPUT') return;
    if (e.key === 'n' || e.key === 'N') completeStep('participant');
    if (e.key === 'p' || e.key === 'P') report('participant');
  });

  // pointer: confirm buttons, Done/Problem panel, simulated touches (desktop: click a part)
  app.onPointer((p) => {
    const rc = new THREE.Raycaster(p.ray.origin, p.ray.direction);
    if (p.kind === 'move') {
      layer?.hover(rc);
      handPanel.setHover(handPanel.hit(rc));
      return;
    }
    if (p.kind !== 'select' || registration?.active) return;
    if (layer?.select(rc)) return;
    const b = handPanel.hit(rc);
    if (b === 'done') return completeStep('participant');
    if (b === 'problem') return report('participant');
    if (parts && p.source === 'mouse' && stepIdx >= 0) {
      const hit = rayToParts(p.ray);
      tel.log('touch', { part: hit ?? -1, hand: 'mouse', simulated: true });
    }
  });

  function rayToParts(ray: THREE.Ray): number | null {
    return parts ? rayToPart(parts, ray, app.objectRoot.matrixWorld) : null;
  }

  // per-frame: gaze AOI, fingertip touches, pose, billboarding, splat sorting
  let lastAoi = '';
  let lastTouch = -1;
  let touchCand = -1;
  let touchSince = 0;
  app.onFrame(() => {
    if (pendingCapture && app.renderer.xr.isPresenting) {
      const resolve = pendingCapture;
      pendingCapture = null;
      captureXRFrame(app).then(resolve, () => resolve(null));
    }
    const cam = app.viewCamera();
    standIn?.updateSort(cam);
    refView?.splat.updateSort(cam);
    layer?.frame(cam);
    const head = app.headPose();
    if (app.renderer.xr.isPresenting) {
      handPanel.visible = stepIdx >= 0;
      handPanel.position.copy(head.position).addScaledVector(head.forward, 0.45).add(new THREE.Vector3(0, -0.28, 0));
      handPanel.face(cam);
    } else handPanel.visible = false;
    if (stepIdx < 0) return;
    // head-gaze AOI
    const rc = new THREE.Raycaster(head.position, head.forward);
    let best = { aoi: 'none', d: Infinity };
    const g = layer?.gazeObjects();
    if (g) {
      for (const [name, objs] of [['label', g.labels], ['panel', g.panels]] as const) {
        const h = rc.intersectObjects(objs as THREE.Object3D[], false)[0];
        if (h && h.distance < best.d) best = { aoi: name, d: h.distance };
      }
      if (g.reference) {
        const h = rc.intersectObject(g.reference, false)[0];
        if (h && h.distance < best.d) best = { aoi: 'reference', d: h.distance };
      }
    }
    const partHit = rayToParts(new THREE.Ray(head.position, head.forward));
    if (partHit !== null) {
      const inv = app.objectRoot.matrixWorld.clone().invert();
      const o = head.position.clone().applyMatrix4(inv);
      const p = parts!.part(partHit);
      const d = p ? o.distanceTo(new THREE.Vector3(...p.centroid)) : Infinity;
      if (d < best.d) best = { aoi: `part:${partHit}`, d };
    }
    if (best.aoi !== lastAoi) {
      tel.log('aoi', { aoi: best.aoi, from: lastAoi });
      lastAoi = best.aoi;
    }
    // fingertip / controller-tip touches
    const tips = [app.fingertip(0), app.fingertip(1), app.controllerTip(0), app.controllerTip(1)].filter(Boolean) as THREE.Vector3[];
    if (parts && tips.length) {
      const inv = app.objectRoot.matrixWorld.clone().invert();
      let touched = -1;
      for (const tp of tips) {
        const q = tp.clone().applyMatrix4(inv);
        const hit = parts.nearestPart([q.x, q.y, q.z], 0.015);
        if (hit) touched = hit.part;
      }
      const now = performance.now();
      if (touched !== touchCand) {
        touchCand = touched;
        touchSince = now;
      } else if (touched !== lastTouch && now - touchSince > 250) {
        tel.log('touch', { part: touched, hand: 'tracked' });
        lastTouch = touched;
      }
    }
    const q = head.quaternion;
    tel.pose([head.position.x, head.position.y, head.position.z, q.x, q.y, q.z, q.w], app.fingertip(0)?.toArray(), app.fingertip(1)?.toArray());
  });

  app.start();
  setStatus(plan ? 'ready - waiting for the experimenter to start a block' : 'no plan for this session');
}

function joinForm(root: HTMLElement): void {
  root.innerHTML = `
    <div class="page narrow">
      <h1>Participant runtime</h1>
      <p>Open this page from the experimenter console, or enter a session id.</p>
      <form id="f" class="row"><input id="sid" placeholder="session id" required><button>Join</button>
      <label><input type="checkbox" id="sim"> desktop simulation</label></form>
    </div>`;
  root.querySelector('#f')!.addEventListener('submit', (e) => {
    e.preventDefault();
    const sid = (root.querySelector('#sid') as HTMLInputElement).value.trim();
    const sim = (root.querySelector('#sim') as HTMLInputElement).checked;
    location.search = `?mode=run&session=${encodeURIComponent(sid)}${sim ? '&sim' : ''}`;
  });
}
