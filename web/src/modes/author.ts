// Part-anchored authoring (Section 5.2). Three authoring surfaces, compared in the formative sessions:
//   splat     the reference splat on the desktop or in VR: selection snaps to a part region
//   frame     a single captured video frame: the click is lifted onto the splat along the camera ray
//   physical  the registered physical reference in passthrough AR: point at the real part
// An anchor is stored as (part identity, offset in the part's local frame, content).

import * as THREE from 'three';
import { api, params } from '../lib/api';
import { PartIndex } from '../lib/partmap';
import { HttpSink, Telemetry } from '../lib/telemetry';
import type { Anchor, Guidance, Landmark, Vec3, WebPartMap } from '../lib/types';
import { Label3D } from '../render/label';
import { loadSplat, type SplatMesh } from '../render/splat';
import { XRApp } from '../xr/app';
import { Registration } from '../xr/registration';

interface InstanceInfo {
  id: string;
  category: string;
  instance: string;
  role: string;
}

interface FrameInfo {
  name: string;
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  w2c: number[][];
}

type Pick = { part: number; point: Vec3 };

export async function authorMode(root: HTMLElement): Promise<void> {
  const sp = params();
  const instances = await api.get<InstanceInfo[]>('/api/instances');
  const inst = sp.get('instance') ?? instances.find((i) => i.role === 'reference')?.id ?? instances[0]?.id;
  if (!inst) {
    root.innerHTML = '<div class="page narrow"><h1>Authoring</h1><p>No instances yet. Run <code>python -m cwar demo</code> or <code>cwar export</code>.</p></div>';
    return;
  }
  const [cat, name] = inst.split('/');
  const web = await api.get<WebPartMap>(`/api/instances/${cat}/${name}/partmap`);
  let parts = new PartIndex(web);
  const guidanceList = await api.get<{ id: string; reference: string }[]>('/api/guidance');
  const gid = sp.get('guidance') ?? guidanceList.find((g) => g.reference === inst)?.id ?? `${cat}-task`;
  let guidance: Guidance = await api.get<Guidance>(`/api/guidance/${gid}`).catch(() => ({
    format: 'cw-guidance', version: 1, id: gid, title: 'New task', category: cat, reference_instance: inst, anchors: [], steps: [],
  }) as Guidance);

  root.innerHTML = `
    <div class="author">
      <header class="bar">
        <strong>Authoring</strong>
        <select id="inst">${instances.map((i) => `<option ${i.id === inst ? 'selected' : ''} value="${i.id}">${i.id} (${i.role})</option>`).join('')}</select>
        <label>Guidance <input id="gid" value="${gid}" size="18"></label>
        <label>Surface <select id="surface"><option value="splat">splat</option><option value="frame">video frame</option><option value="physical">physical (AR)</option></select></label>
        <span id="xr"></span>
        <span class="spacer"></span>
        <label class="muted"><input type="checkbox" id="logsession"> log as formative session</label>
        <button id="save" class="primary">Save guidance</button>
      </header>
      <div class="split">
        <div id="stage" class="stage"><img id="frame" class="frame hidden" alt=""></div>
        <aside>
          <section>
            <h2>Task</h2>
            <input id="title" value="" placeholder="Task title">
          </section>
          <section>
            <h2>Steps</h2>
            <ol id="steps" class="steps"></ol>
            <div class="row"><input id="text" placeholder="Instruction, then click a part"><select id="ctype">
              <option value="instruction">instruction</option><option value="label">label</option><option value="glyph">data glyph</option></select></div>
            <p class="muted" id="hint">Type an instruction and click the part it belongs to.</p>
          </section>
          <section>
            <h2>Part</h2>
            <div id="part" class="muted">Hover or click a part.</div>
            <div class="row"><input id="pname" placeholder="name (e.g. seatpost_clamp)"><input id="pconcept" placeholder="concept (e.g. clamp)"></div>
            <div class="row"><input id="plabel" placeholder="label shown to people"><button id="psave">Save part</button></div>
            <div class="row"><button id="merge" class="ghost">Merge with next clicked part</button></div>
          </section>
          <section>
            <h2>Landmarks <span class="muted">(registration)</span></h2>
            <ol id="landmarks"></ol>
            <div class="row"><button id="addlm" class="ghost">Add landmark (click a point)</button><button id="savelm" class="ghost">Save landmarks</button></div>
          </section>
          <section id="framepick" class="hidden">
            <h2>Frame</h2>
            <select id="frames"></select>
          </section>
        </aside>
      </div>
    </div>`;
  const $ = <T extends HTMLElement = HTMLElement>(id: string) => root.querySelector<T>(`#${id}`)!;
  ($('title') as HTMLInputElement).value = guidance.title;
  const app = new XRApp($('stage'), { ar: true, vr: true });
  await app.addXRButtons($('xr'));
  const splat: SplatMesh = await loadSplat(`/api/instances/${cat}/${name}/splat`, web.aliases ?? {});
  app.objectRoot.add(splat);
  app.setObjectTransform(new THREE.Matrix4());
  app.frameObject(new THREE.Vector3(...parts.center()), parts.size());
  let tel: Telemetry | null = null;
  const log = (type: string, f: Record<string, unknown> = {}) => tel?.log(type, { surface: surface(), ...f });
  const surface = () => ($('surface') as HTMLSelectElement).value as 'splat' | 'frame' | 'physical';

  let hoverPart = -1;
  let selected = -1;
  let merging = false;
  let addingLandmark = false;
  let landmarks: Landmark[] = [...(web.landmarks ?? [])];
  const labels = new Map<string, Label3D>();

  function refreshTints(): void {
    splat.clearTints();
    if (hoverPart >= 0) splat.setPartTint(hoverPart, 0xfff3a0, 0.45);
    if (selected >= 0) splat.setPartTint(selected, 0x7cc4ff, 0.6);
  }

  function renderSteps(): void {
    const anchors = new Map(guidance.anchors.map((a) => [a.id, a]));
    $('steps').innerHTML = guidance.steps.map((s, i) => {
      const a = anchors.get(s.anchor);
      return `<li data-i="${i}"><span>${s.text}</span> <span class="muted">on ${a ? parts.label(a.part_id) : '?'}</span>
        <button data-up="${i}" class="ghost">up</button><button data-down="${i}" class="ghost">down</button><button data-del="${i}" class="ghost">delete</button></li>`;
    }).join('');
    $('steps').querySelectorAll<HTMLButtonElement>('button').forEach((b) => {
      b.onclick = () => {
        const i = Number(b.dataset.up ?? b.dataset.down ?? b.dataset.del);
        if (b.dataset.up && i > 0) [guidance.steps[i - 1], guidance.steps[i]] = [guidance.steps[i], guidance.steps[i - 1]];
        if (b.dataset.down && i < guidance.steps.length - 1) [guidance.steps[i + 1], guidance.steps[i]] = [guidance.steps[i], guidance.steps[i + 1]];
        if (b.dataset.del) {
          const [s] = guidance.steps.splice(i, 1);
          guidance.anchors = guidance.anchors.filter((a) => a.id !== s.anchor);
          log('anchor_deleted', { anchor: s.anchor });
        }
        guidance.steps.forEach((s, k) => {
          const a = guidance.anchors.find((x) => x.id === s.anchor);
          if (a) a.content.step = k + 1;
        });
        renderSteps();
        renderLabels();
      };
    });
  }

  function renderLabels(): void {
    for (const l of labels.values()) {
      app.objectRoot.remove(l);
      l.dispose();
    }
    labels.clear();
    guidance.steps.forEach((s, i) => {
      const a = guidance.anchors.find((x) => x.id === s.anchor);
      if (!a) return;
      const l = new Label3D(s.text, new THREE.Vector3(...a.position), new THREE.Vector3(...parts.labelPosition(a.position, 0.1)),
        { badge: String(i + 1), width: 0.1 });
      app.objectRoot.add(l);
      labels.set(a.id, l);
    });
  }

  function renderLandmarks(): void {
    $('landmarks').innerHTML = landmarks.map((l) => `<li>${l.id}: ${l.hint} <span class="muted">(${l.position.map((x) => x.toFixed(3)).join(', ')})</span></li>`).join('');
  }

  function showPart(pid: number): void {
    const p = parts.part(pid);
    if (!p) return;
    $('part').innerHTML = `#${p.id} <strong>${parts.label(pid)}</strong> <span class="muted">${p.concept || 'no concept'} - ${p.n} Gaussians</span>`;
    ($('pname') as HTMLInputElement).value = p.name;
    ($('pconcept') as HTMLInputElement).value = p.concept;
    ($('plabel') as HTMLInputElement).value = p.label;
  }

  async function onPick(pick: Pick | null): Promise<void> {
    if (!pick) return;
    if (addingLandmark) {
      const id = `L${landmarks.length + 1}`;
      landmarks.push({ id, position: pick.point, hint: `point on the ${parts.label(pick.part)}` });
      addingLandmark = false;
      renderLandmarks();
      return;
    }
    if (merging && selected >= 0 && pick.part !== selected) {
      await api.post(`/api/instances/${cat}/${name}/merge`, { keep: selected, merge: [pick.part] });
      log('parts_merged', { keep: selected, merge: pick.part });
      const fresh = await api.get<WebPartMap>(`/api/instances/${cat}/${name}/partmap`);
      parts = new PartIndex(fresh);
      merging = false;
      $('merge').classList.remove('active');
      showPart(selected);
      return;
    }
    selected = parts.resolve(pick.part);
    showPart(selected);
    refreshTints();
    const text = ($('text') as HTMLInputElement).value.trim();
    if (!text) return;
    const snapped = parts.snap(selected, pick.point);
    const n = guidance.anchors.length + 1;
    let id = `a${n}`;
    while (guidance.anchors.some((a) => a.id === id)) id += '_';
    const anchor: Anchor = {
      id, part_id: selected, part_name: parts.part(selected)?.name ?? '', part_label: parts.label(selected),
      offset: parts.pointToOffset(selected, snapped).map((v) => +v.toFixed(5)) as Vec3, position: snapped,
      content: { type: ($('ctype') as HTMLSelectElement).value as Anchor['content']['type'], text, step: guidance.steps.length + 1 },
    };
    guidance.anchors.push(anchor);
    guidance.steps.push({ id: `s${guidance.steps.length + 1}_${id}`, anchor: id, text, target_part: anchor.part_name });
    ($('text') as HTMLInputElement).value = '';
    log('anchor_created', { anchor: id, part: selected, offset: anchor.offset });
    renderSteps();
    renderLabels();
  }

  function pickSplat(ray: THREE.Ray): Pick | null {
    const hit = splat.pick(ray);
    if (!hit || hit.part < 0) return null;
    return { part: parts.resolve(hit.part), point: [hit.point.x, hit.point.y, hit.point.z] };
  }

  app.onPointer((p) => {
    if (surface() === 'frame') return;
    if (registration?.active) return;
    if (p.kind === 'move') {
      const hit = pickSplat(p.ray);
      const hp = hit ? hit.part : -1;
      if (hp !== hoverPart) {
        hoverPart = hp;
        refreshTints();
        if (hp >= 0 && selected < 0) showPart(hp);
      }
    } else if (p.kind === 'select') {
      void onPick(pickSplat(p.ray));
    }
  });
  app.onFrame(() => {
    const cam = app.viewCamera();
    splat.updateSort(cam);
    for (const l of labels.values()) l.face(cam);
  });

  // video-frame surface: click a captured frame, lift the pixel onto the splat along the camera ray
  const frames = await api.get<FrameInfo[]>(`/api/instances/${cat}/${name}/frames`).catch(() => [] as FrameInfo[]);
  ($('frames') as HTMLSelectElement).innerHTML = frames.map((f, i) => `<option value="${i}">${f.name}</option>`).join('');
  const img = $('frame') as HTMLImageElement;
  const showFrame = () => {
    const f = frames[Number(($('frames') as HTMLSelectElement).value) || 0];
    if (f) img.src = `/api/instances/${cat}/${name}/frames/${encodeURIComponent(f.name)}`;
  };
  $('frames').onchange = showFrame;
  img.addEventListener('click', (e) => {
    const f = frames[Number(($('frames') as HTMLSelectElement).value) || 0];
    if (!f) return;
    const r = img.getBoundingClientRect();
    const u = ((e.clientX - r.left) / r.width) * f.width;
    const v = ((e.clientY - r.top) / r.height) * f.height;
    const R = f.w2c;
    // camera ray in OpenCV convention -> world
    const dc = new THREE.Vector3((u - f.cx) / f.fx, (v - f.cy) / f.fy, 1);
    const Rm = new THREE.Matrix3().set(R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]);
    const t = new THREE.Vector3(R[0][3], R[1][3], R[2][3]);
    const RtT = Rm.clone().transpose();
    const origin = t.clone().applyMatrix3(RtT).multiplyScalar(-1);
    const dir = dc.applyMatrix3(RtT).normalize();
    void onPick(pickSplat(new THREE.Ray(origin, dir)));
  });
  $('surface').onchange = () => {
    const s = surface();
    img.classList.toggle('hidden', s !== 'frame');
    $('framepick').classList.toggle('hidden', s !== 'frame');
    if (s === 'frame') showFrame();
    splat.visible = s !== 'physical' || !app.renderer.xr.isPresenting;
    log('surface_changed', {});
  };

  // physical surface: register the reference object, then point at real parts in passthrough
  let registration: Registration | null = null;
  app.renderer.xr.addEventListener('sessionstart', () => {
    if (surface() === 'physical' && landmarks.length >= 3) {
      registration = new Registration(app, landmarks, () => {
        splat.setOpacity(0.25);
        log('registered', {});
      });
      registration.start();
    }
  });

  $('psave').onclick = async () => {
    if (selected < 0) return;
    const body = { name: ($('pname') as HTMLInputElement).value, concept: ($('pconcept') as HTMLInputElement).value, label: ($('plabel') as HTMLInputElement).value };
    await api.patch(`/api/instances/${cat}/${name}/parts/${selected}`, body);
    const fresh = await api.get<WebPartMap>(`/api/instances/${cat}/${name}/partmap`);
    parts = new PartIndex(fresh);
    log('part_renamed', { part: selected, ...body });
    showPart(selected);
    renderSteps();
  };
  $('merge').onclick = () => {
    merging = !merging;
    $('merge').classList.toggle('active', merging);
  };
  $('addlm').onclick = () => (addingLandmark = true);
  $('savelm').onclick = async () => {
    await api.put(`/api/instances/${cat}/${name}/landmarks`, landmarks);
    log('landmarks_saved', { n: landmarks.length });
  };
  $('inst').onchange = () => (location.search = `?mode=author&instance=${($('inst') as HTMLSelectElement).value}`);
  $('logsession').onchange = async () => {
    if (($('logsession') as HTMLInputElement).checked && !tel) {
      const pid = prompt('Participant id for this formative session') ?? 'formative';
      const s = await api.post<{ session: string }>('/api/sessions', { study: 'formative', participant: pid, mode: 'authoring', device: navigator.userAgent });
      tel = new Telemetry(new HttpSink(s.session), 'author');
      tel.log('session_start', { participant: pid, study: 'formative', mode: 'authoring', instance: inst });
    }
  };
  $('save').onclick = async () => {
    guidance.id = ($('gid') as HTMLInputElement).value.trim() || guidance.id;
    guidance.title = ($('title') as HTMLInputElement).value;
    guidance.reference_instance = inst;
    guidance.category = cat;
    await api.put(`/api/guidance/${guidance.id}`, guidance);
    log('guidance_saved', { id: guidance.id, n: guidance.anchors.length });
    $('save').textContent = 'Saved';
    setTimeout(() => ($('save').textContent = 'Save guidance'), 1200);
  };
  (window as unknown as { cw: unknown }).cw = { app, splat, guidance: () => guidance, onPick };
  renderSteps();
  renderLabels();
  renderLandmarks();
  app.start();
}
