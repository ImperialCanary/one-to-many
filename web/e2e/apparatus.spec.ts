import { expect, test, type Page } from '@playwright/test';

interface SessionRes {
  session: string;
}

async function newSession(page: Page, participant = 'P01', study = 'study1'): Promise<string> {
  const res = await page.request.post('/api/sessions', { data: { study, participant, mode: 'e2e', device: 'playwright' } });
  expect(res.ok()).toBeTruthy();
  const sid = ((await res.json()) as SessionRes).session;
  // test sessions must never enter an analysis: mark them excluded right away
  await page.request.post(`/api/sessions/${encodeURIComponent(sid)}/exclude`, { data: { exclude: true, reason: 'e2e test' } });
  return sid;
}

async function events(page: Page, sid: string, tail = 400): Promise<{ type: string; [k: string]: unknown }[]> {
  const res = await page.request.get(`/api/sessions/${encodeURIComponent(sid)}?tail=${tail}`);
  return (await res.json()).events;
}

interface DisplayMessage {
  type: string;
  block: number;
  step: number;
  display: null | {
    position: number[]; confidence: number; source?: string; displayed_part: number;
    candidates: { part: number; prob: number; position: number[]; placed?: boolean }[];
  };
  confirm_required?: unknown;
  pending?: boolean;
  source?: string;
  live?: Record<string, unknown>;
}

/**
 * The display messages the runtime sends, as they reach a page over the session channel (call before page.goto).
 * The "pending" notes it sends while the pipeline runs are counted apart, in `pending`.
 */
function displayMessages(page: Page): DisplayMessage[] & { pending: DisplayMessage[] } {
  const out = Object.assign([] as DisplayMessage[], { pending: [] as DisplayMessage[] });
  page.on('websocket', (ws) => ws.on('framereceived', (f) => {
    try {
      const m = JSON.parse(String(f.payload)) as DisplayMessage;
      if (m.type === 'display') (m.pending ? out.pending : out).push(m);
    } catch {
      /* not JSON */
    }
  }));
  return out;
}

/**
 * The `method` form field of every POST /api/transfer a page sends (null where the field was not sent). The
 * page's fetch is wrapped, because the browser does not show a test the body of a request that carries files.
 * Call before page.goto; the returned function reads the list.
 */
async function transferMethods(page: Page): Promise<() => Promise<(string | null)[]>> {
  await page.addInitScript(() => {
    const w = window as unknown as { transferMethods: (string | null)[] };
    w.transferMethods = [];
    const send = window.fetch.bind(window);
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/api/transfer') && init?.body instanceof FormData) {
        w.transferMethods.push(init.body.get('method') as string | null);
      }
      return send(input, init);
    };
  });
  return () => page.evaluate(() => (window as unknown as { transferMethods: (string | null)[] }).transferMethods);
}

interface SentPlacement {
  anchor_id: string;
  target_part: number | null;
  source: string;
}

/**
 * The body of every answer to POST /api/transfer that a page received, in order (null where it was not JSON).
 * Call before page.goto; the returned function reads the list.
 */
async function transferResponses(page: Page): Promise<() => Promise<({ placements: SentPlacement[] } | null)[]>> {
  await page.addInitScript(() => {
    const w = window as unknown as { transferResponses: unknown[] };
    w.transferResponses = [];
    const send = window.fetch.bind(window);
    window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const res = await send(input, init);
      if (String(input).endsWith('/api/transfer')) w.transferResponses.push(await res.clone().json().catch(() => null));
      return res;
    };
  });
  return () => page.evaluate(() => (window as unknown as { transferResponses: ({ placements: SentPlacement[] } | null)[] }).transferResponses);
}

interface PlanSteps {
  blocks: { steps: { anchor_id: string; target_part: number; part_name: string; text: string }[] }[];
}

/** The plan of the one participant of a study made by liveStudy. */
async function planOf(page: Page, study: string): Promise<PlanSteps> {
  return (await (await page.request.get(`/api/studies/${study}/plans/P01`)).json()) as PlanSteps;
}

interface TargetParts {
  parts: { id: number; name: string; label: string }[];
}

/** The parts of the espresso target, with the words the runtime uses for one (PartIndex.label). */
async function targetParts(page: Page): Promise<{ parts: TargetParts['parts']; name: (id: number) => string; label: (id: number) => string }> {
  const pm = (await (await page.request.get('/api/instances/espresso/t1/partmap')).json()) as TargetParts;
  const part = (id: number) => pm.parts.find((p) => p.id === id)!;
  return { parts: pm.parts, name: (id) => part(id).name, label: (id) => part(id).label || part(id).name.replace(/_/g, ' ') };
}

/** A one-block live study on the espresso pair, under the given technique. */
async function liveStudy(page: Page, study: string, technique: string): Promise<string> {
  const cfg = { title: study, factor: 'anchoring', conditions: ['live'], technique, tasks: ['espresso-shot@espresso/t1'],
    n_participants: 1, steps_per_block: 2 };
  expect((await page.request.post(`/api/studies/${study}/plans`, { data: { config: cfg } })).ok()).toBeTruthy();
  return newSession(page, 'P01', study);
}

/** What contract 4 promises about a displayed live placement: one point for every technique. */
function expectPinnedOnPlacement(m: DisplayMessage): void {
  const d = m.display!;
  expect(d.source).toBe(m.source);
  expect(d.candidates.length).toBeGreaterThan(0);
  expect(d.candidates[0].placed).toBe(true);
  expect(d.candidates[0].position).toEqual(d.position);
  expect(d.candidates[0].part).toBe(d.displayed_part);
  expect(d.candidates.filter((c) => c.placed)).toHaveLength(1);
}

const KIND = { match: 'matched part', geometry: 'geometry fallback', dense: 'dense spot match', none: 'nothing placed' } as const;

test('home lists instances, guidance and studies', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('body[data-ready="1"]')).toBeVisible();
  await expect(page.getByRole('heading', { name: /Confidently Wrong/ })).toBeVisible();
  await expect(page.getByRole('link', { name: 'bicycle/ref' })).toBeVisible();
  await expect(page.getByText('study1', { exact: false }).first()).toBeVisible();
});

test('questionnaire submission is scored and logged', async ({ page }) => {
  const sid = await newSession(page);
  await page.goto(`/?mode=questionnaire&session=${encodeURIComponent(sid)}&block=0&instruments=nasa_tlx,trust_jian`);
  await expect(page.locator('body[data-ready="1"]')).toBeVisible();
  // NASA-TLX: pick the 11th tick (50) on every scale; trust: answer 4 everywhere
  for (const item of ['mental', 'physical', 'temporal', 'performance', 'effort', 'frustration']) {
    await page.locator(`input[name="nasa_tlx.${item}"][value="50"]`).check();
  }
  for (let i = 1; i <= 12; i++) await page.locator(`input[name="trust_jian.j${i}"][value="4"]`).check();
  await page.getByRole('button', { name: 'Submit' }).click();
  await expect(page.getByRole('heading', { name: 'Thank you' })).toBeVisible();
  const ev = (await events(page, sid)).filter((e) => e.type === 'questionnaire');
  expect(ev.map((e) => e.instrument).sort()).toEqual(['nasa_tlx', 'trust_jian']);
  const tlx = ev.find((e) => e.instrument === 'nasa_tlx') as unknown as { scores: { tlx_raw: number } };
  expect(tlx.scores.tlx_raw).toBe(50);
});

test('console drives the desktop-simulation runtime through a block', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1100, height: 760 } });
  const consolePage = await ctx.newPage();
  const sid = await newSession(consolePage, 'P02');
  const runtime = await ctx.newPage();
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  await consolePage.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(consolePage.locator('#presence')).toHaveText('runtime connected');
  const plan = await (await consolePage.request.get('/api/studies/study1/plans/P02')).json();
  const nSteps = plan.blocks[0].steps.length;
  await consolePage.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/', { timeout: 60_000 });
  await expect(consolePage.locator('#truth')).toContainText('true part');
  // the participant reports a problem on step 1, the experimenter codes a wrong-part action on step 2
  await runtime.locator('#problem').click();
  await runtime.keyboard.press('n');
  await expect(runtime.locator('#status')).toContainText('step 2/');
  await consolePage.locator('#wrong').click();
  for (let s = 1; s < nSteps; s++) {
    await runtime.keyboard.press('n');
    await runtime.waitForTimeout(150);
  }
  await expect(runtime.locator('#overlay')).toContainText('questionnaire', { timeout: 20_000 });
  await expect(consolePage.locator('#q')).toContainText('open questionnaire');
  // the 3D stand-in object actually rendered: bright splat pixels on the dark stage
  const bright = await runtime.evaluate(() => {
    const app = (window as unknown as { cw: { app: { renderer: { getContext: () => WebGL2RenderingContext } } } }).cw.app;
    const gl = app.renderer.getContext();
    const w = gl.drawingBufferWidth;
    const h = gl.drawingBufferHeight;
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let n = 0;
    for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] > 240) n++;
    return n / (w * h);
  });
  expect(bright).toBeGreaterThan(0.01);
  await runtime.evaluate(() => (window as unknown as { cw: { tel: { flush: () => Promise<void> } } }).cw.tel.flush());
  await consolePage.waitForTimeout(1500);
  const ev = await events(consolePage, sid, 2000);
  const types = ev.map((e) => e.type);
  expect(types.filter((t) => t === 'step_start').length).toBe(nSteps);
  expect(types.filter((t) => t === 'step_end').length).toBe(nSteps);
  expect(types).toContain('block_end');
  expect(types).toContain('report');
  expect(ev.some((e) => e.type === 'code' && e.code === 'wrong_part_action')).toBeTruthy();
  expect(ev.some((e) => e.type === 'aoi')).toBeTruthy();
  const first = ev.find((e) => e.type === 'step_start')!;
  expect(first).toMatchObject({ block: 0, step: 0 });
  expect(first).toHaveProperty('error_class');
  await ctx.close();
});

test('authoring: click a part to anchor an instruction, then save', async ({ page }) => {
  const gid = `e2e-cabinet-${Date.now()}`;
  await page.goto(`/?mode=author&instance=cabinet/ref&guidance=${gid}`);
  await expect(page.locator('body[data-ready="1"]')).toBeVisible({ timeout: 60_000 });
  await page.locator('#text').fill('Tighten this screw');
  const canvas = page.locator('#stage canvas');
  const box = (await canvas.boundingBox())!;
  // try a few points around the centre of the framed object until one lands on a part
  let added = false;
  for (const [fx, fy] of [[0.5, 0.5], [0.45, 0.45], [0.55, 0.55], [0.5, 0.4], [0.5, 0.6]]) {
    await page.mouse.click(box.x + box.width * fx, box.y + box.height * fy);
    if ((await page.locator('#steps li').count()) > 0) {
      added = true;
      break;
    }
  }
  expect(added).toBeTruthy();
  await expect(page.locator('#steps li').first()).toContainText('Tighten this screw');
  await page.locator('#save').click();
  await expect.poll(async () => (await page.request.get(`/api/guidance/${gid}`)).status(), { timeout: 20_000 }).toBe(200);
  const g = await (await page.request.get(`/api/guidance/${gid}`)).json();
  expect(g.anchors.length).toBe(1);
  expect(g.anchors[0].offset).toHaveLength(3);
  expect(g.steps[0].text).toBe('Tighten this screw');
  expect((await page.request.delete(`/api/guidance/${gid}`)).ok()).toBeTruthy();
});

test('WebGL splat renderer matches the Python rasterizer', async ({ page }) => {
  await page.goto('/?mode=author&instance=espresso/ref&guidance=parity-check');
  await expect(page.locator('body[data-ready="1"]')).toBeVisible({ timeout: 60_000 });
  const frames = await (await page.request.get('/api/instances/espresso/ref/frames')).json();
  const f = frames[3];
  const psnr = await page.evaluate(async (frame) => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const cw = (window as unknown as { cw: { app: any; splat: any } }).cw;
    const app = cw.app;
    app.scene.traverse((o: any) => {
      if (o !== app.scene && o !== app.objectRoot && o !== cw.splat && !o.isLight) o.visible = false;
    });
    cw.splat.visible = true;
    cw.splat.clearTints();
    app.scene.background = new app.scene.background.constructor(1, 1, 1);
    const w = frame.width;
    const h = frame.height;
    app.renderer.setPixelRatio(1);
    app.renderer.setSize(w, h, false);
    const cam = app.camera;
    cam.fov = (2 * Math.atan(h / (2 * frame.fy)) * 180) / Math.PI;
    cam.aspect = w / h;
    cam.near = 0.01;
    cam.updateProjectionMatrix();
    const R = frame.w2c;
    const center = [0, 1, 2].map((i) => -(R[0][i] * R[0][3] + R[1][i] * R[1][3] + R[2][i] * R[2][3]));
    const fwd = [R[2][0], R[2][1], R[2][2]];
    cam.up.set(0, 1, 0);
    cam.position.set(center[0], center[1], center[2]);
    app.controls.target.set(center[0] + fwd[0], center[1] + fwd[1], center[2] + fwd[2]);
    app.controls.update();
    cam.updateMatrixWorld();
    await cw.splat.sortNow(cam);
    await new Promise((r) => setTimeout(r, 600));
    app.renderer.render(app.scene, cam);
    const gl = app.renderer.domElement as HTMLCanvasElement;
    const img = new Image();
    img.src = `/api/instances/espresso/ref/frames/${frame.name}`;
    await img.decode();
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d')!;
    ctx.drawImage(gl, 0, 0, w, h);
    const a = ctx.getImageData(0, 0, w, h).data;
    ctx.drawImage(img, 0, 0, w, h);
    const b = ctx.getImageData(0, 0, w, h).data;
    let se = 0;
    let n = 0;
    for (let i = 0; i < a.length; i += 4) {
      for (let k = 0; k < 3; k++) {
        const d = a[i + k] - b[i + k];
        se += d * d;
        n++;
      }
    }
    return 10 * Math.log10((255 * 255) / (se / n));
  }, f);
  console.log(`render parity PSNR: ${psnr.toFixed(2)} dB`);
  expect(psnr).toBeGreaterThan(24);
});

test('live condition: the transfer pipeline places anchors at run time (desktop simulation)', async ({ browser }) => {
  test.setTimeout(300_000);
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 } });
  const page = await ctx.newPage();
  const sid = await liveStudy(page, 'e2e-live', 'plain');
  const plan = (await planOf(page, 'e2e-live')).blocks[0].steps;
  const target = await targetParts(page);
  const runtime = await ctx.newPage();
  const methods = await transferMethods(runtime);
  const responses = await transferResponses(runtime);
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  const displays = displayMessages(page);
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/2', { timeout: 240_000 });
  await runtime.evaluate(() => (window as unknown as { cw: { tel: { flush: () => Promise<void> } } }).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'step_start').length, { timeout: 20_000 }).toBe(1);
  const start = (await events(page, sid)).find((e) => e.type === 'step_start')!;
  expect(start.live).toBe(true);
  expect(['match', 'geometry', 'dense', 'none']).toContain(start.source);
  expect(['correct', 'geometric', 'semantic', 'gross', 'missing']).toContain(start.error_class);
  // how the transfer ran, from the top level of the response: neither the plan nor the URL names a method, so
  // none is sent and the server's default runs
  expect(await methods()).toEqual([null]);
  expect(['parts', 'hybrid', 'dense']).toContain(start.method);
  expect(start.method_requested).toBeNull();
  // nobody named one, so the kind of the pair chose it (or the server's CWAR_TRANSFER_METHOD, where one is set):
  // hybrid on this pair of different models, unless the server says why it fell back to the part matcher
  expect(['pair_kind', 'environment']).toContain(start.method_source);
  if (start.method_source === 'pair_kind' && start.method !== 'hybrid') expect(typeof start.method_fallback).toBe('string');
  expect(start.frame).toBe('object'); // the simulation's object_to_world is the identity: a rigid pose
  expect(typeof start.canonical).toBe('boolean');
  expect(typeof start.canonical_reason).toBe('string');
  expect(start.pair_kind).toBe('different_model'); // two procedural instances carry no product model
  expect(start).toHaveProperty('model_source');
  expect(start.truth_source).toBe('spot'); // the target's export holds the marked spot of every step of this task
  expect(typeof start.needs_confirmation).toBe('boolean');
  expect(start.confirm_required).toBe(false); // only the confirm technique asks
  // the step is logged with the part the server scored it against (the part of the marked spot), not the plan's
  const sent = (k: number) => responses().then((r) => r[k]!.placements.find((p) => p.anchor_id === plan[k].anchor_id)!);
  const scored = [(await sent(0)).target_part!];
  expect(typeof scored[0]).toBe('number');
  expect(start.target_part).toBe(scored[0]);
  expect(start.target_name).toBe(target.name(scored[0]));
  expect(start.scored_by).toBe(start.source === 'none' ? null : 'server');

  // the display message that reaches the console
  await expect.poll(() => displays.length, { timeout: 20_000 }).toBe(1);
  expect(displays.pending).toMatchObject([{ block: 0, step: 0 }]); // sent while the pipeline ran
  const m = displays[0];
  expect(m).toMatchObject({ block: 0, step: 0, source: start.source, confirm_required: false });
  expect(m.live).toMatchObject({ live: true, source: start.source, method: start.method, pair_kind: 'different_model' });
  await expect(page.locator('#truth')).toContainText(`true part: ${target.name(scored[0])}`);
  if (m.display) {
    expectPinnedOnPlacement(m);
    expect(m.display.confidence).toBe(start.confidence);
    expect(m.display).toMatchObject({ target_part: scored[0], target_name: target.name(scored[0]) });
    await expect(page.locator('#truth')).toContainText(`confidence ${(m.display.confidence * 100).toFixed(0)}%`);
  } else {
    expect(['none']).toContain(m.source);
    await expect(page.locator('#truth')).toContainText('nothing displayed');
  }
  // the truth panel says which kind of placement the pipeline made, and how the transfer ran
  await expect(page.locator('#truth')).toContainText(`live placement: ${KIND[m.source as keyof typeof KIND]}`);
  await expect(page.locator('#truth')).toContainText(`transfer: method ${String(start.method)} - pair different model - canonical frame`);
  if (start.p_not_visible != null) await expect(page.locator('#truth')).toContainText('P(part not visible)');

  // the second step is placed on its own frame and reported the same way
  await runtime.keyboard.press('n');
  await expect(runtime.locator('#status')).toContainText('step 2/2', { timeout: 120_000 });
  await expect.poll(() => displays.length, { timeout: 20_000 }).toBe(2);
  expect(displays[1]).toMatchObject({ block: 0, step: 1 });
  expect(typeof displays[1].confirm_required).toBe('boolean');
  expect(['match', 'geometry', 'dense', 'none']).toContain(displays[1].source);
  if (displays[1].display) expectPinnedOnPlacement(displays[1]);
  await expect(page.locator('#truth')).toContainText(`live placement: ${KIND[displays[1].source as keyof typeof KIND]}`);
  expect(await methods()).toEqual([null, null]);
  scored.push((await sent(1)).target_part!);
  await runtime.evaluate(() => (window as unknown as { cw: { tel: { flush: () => Promise<void> } } }).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'step_start').length, { timeout: 20_000 }).toBe(2);
  const second = (await events(page, sid)).filter((e) => e.type === 'step_start')[1];
  expect(second.target_part).toBe(scored[1]);
  await expect(page.locator('#truth')).toContainText(`true part: ${target.name(scored[1])}`);
  // on the demo pair the second step (the power switch, authored on the piece "body") is one where the two differ
  console.log(`live steps: plan targets ${plan.map((st) => st.target_part)}, scored against ${scored}`);
  await ctx.close();
});

test('live condition under the confirm technique: a dense spot match asks before it is shown', async ({ browser }) => {
  test.setTimeout(300_000);
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 } });
  const page = await ctx.newPage();
  const sid = await liveStudy(page, 'e2e-live-confirm', 'confirm');
  const plan = (await planOf(page, 'e2e-live-confirm')).blocks[0].steps;
  const target = await targetParts(page);
  const runtime = await ctx.newPage();
  const methods = await transferMethods(runtime);
  const responses = await transferResponses(runtime);
  // ?transfer=dense: every step is placed by spot matching, which is a fallback like the geometric one
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim&transfer=dense`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  const displays = displayMessages(page);
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/2', { timeout: 240_000 });
  await expect.poll(() => displays.length, { timeout: 20_000 }).toBe(1);
  expect(await methods()).toEqual(['dense']);
  const m = displays[0];
  expect(m.source).toBe('dense');
  expect(m.live).toMatchObject({ method: 'dense', method_requested: 'dense', canonical: false, needs_confirmation: true });
  expect(typeof m.live!.similarity).toBe('number');
  expect(m.confirm_required).toBe(true);
  expectPinnedOnPlacement(m);
  await expect(page.locator('#truth')).toContainText('live placement: dense spot match');
  await expect(page.locator('#truth')).toContainText('confirm prompt');

  // the runtime asks "Is this the <part>?" on the placement instead of showing the instruction
  type Layer = { confirmState: string; labels: { text: string }[]; confirmPanel: { visible: boolean; position: { clone: () => Vec; x: number } ; localToWorld: (v: Vec) => Vec } };
  type Vec = { set: (x: number, y: number, z: number) => Vec; project: (c: unknown) => Vec; x: number; y: number };
  type Cw = { cw: { app: { camera: unknown; renderer: { domElement: HTMLCanvasElement } }; debug: { layer: () => Layer }; tel: { flush: () => Promise<void> } } };
  const state = () => runtime.evaluate(() => (window as unknown as Cw).cw.debug.layer().confirmState);
  expect(await state()).toBe('asking');
  // the question names the part the server scored the step against, which is where the right spot is
  const asked = () => runtime.evaluate(() => (window as unknown as Cw).cw.debug.layer().labels.map((l) => l.text));
  const sent = (k: number) => responses().then((r) => r[k]!.placements.find((p) => p.anchor_id === plan[k].anchor_id)!);
  expect(await asked()).toEqual([`Is this the ${target.label((await sent(0)).target_part!)}?`]);
  await runtime.evaluate(() => (window as unknown as Cw).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'confirm_shown').length, { timeout: 20_000 }).toBe(1);
  const ev = await events(page, sid);
  expect(ev.find((e) => e.type === 'confirm_shown')).toMatchObject({ block: 0, step: 0, rank: 1, part: m.display!.candidates[0].part });
  expect(ev.find((e) => e.type === 'step_start')).toMatchObject({ live: true, source: 'dense', method: 'dense', confirm_required: true });
  // the prompt belongs to its step: the analysis counts only what follows the step's step_start
  expect(ev.findIndex((e) => e.type === 'confirm_shown')).toBeGreaterThan(ev.findIndex((e) => e.type === 'step_start'));

  // answer "Yes" with the mouse: the instruction then sits on the confirmed placement
  const yes = await runtime.evaluate(() => {
    const cw = (window as unknown as Cw).cw;
    const panel = cw.debug.layer().confirmPanel;
    // the centre of the "Yes" button: the left half of the panel's lower band (see render/panel.ts)
    const v = panel.localToWorld(panel.position.clone().set(-0.0375, -0.009, 0)).project(cw.app.camera);
    const r = cw.app.renderer.domElement.getBoundingClientRect();
    return { x: r.left + ((v.x + 1) / 2) * r.width, y: r.top + ((1 - v.y) / 2) * r.height, visible: panel.visible,
      inside: Math.abs(v.x) < 1 && Math.abs(v.y) < 1 };
  });
  expect(yes.visible).toBe(true);
  expect(yes.inside).toBe(true);
  await runtime.mouse.click(yes.x, yes.y);
  await expect.poll(state, { timeout: 10_000 }).toBe('confirmed');
  await runtime.evaluate(() => (window as unknown as Cw).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'confirm_response').length, { timeout: 20_000 }).toBe(1);
  expect((await events(page, sid)).find((e) => e.type === 'confirm_response')).toMatchObject({ response: 'yes', rank: 1 });
  expect(await asked()).toEqual([plan[0].text]);

  // the second step (on the demo pair: the power switch, whose anchor was authored on the piece "body")
  await runtime.keyboard.press('n');
  await expect(runtime.locator('#status')).toContainText('step 2/2', { timeout: 120_000 });
  expect(await state()).toBe('asking');
  const scored = (await sent(1)).target_part!;
  expect(await asked()).toEqual([`Is this the ${target.label(scored)}?`]);
  console.log(`confirm step 2: plan target ${plan[1].target_part} (${plan[1].part_name}), scored against ${scored} (${target.name(scored)})`);
  await ctx.close();
});

/** A surface point of a part of the espresso target (the first sample of its exported part map). */
async function pointOn(page: Page, part: number): Promise<number[]> {
  const pm = (await (await page.request.get('/api/instances/espresso/t1/partmap')).json()) as { points: Record<string, number[][]> };
  return pm.points[String(part)][0];
}

/** A scored answer of POST /api/transfer (contract 4) holding one placement on `xyz`, without running the pipeline. */
function cannedTransfer(anchor: string, part: number, xyz: number[], source: 'match' | 'geometry', confirm: boolean): string {
  const confidence = source === 'match' ? 0.9 : 0.07;
  return JSON.stringify({
    placements: [{ anchor_id: anchor, ref_part: 0, region: source === 'match' ? 2 : -1, region_id: null, uv: [10, 10], xyz,
      xyz_object: xyz, confidence, source, p_not_visible: 0.1, model_source: 'canonical', confirm_required: confirm,
      candidates: [{ region: -1, region_id: null, prob: confidence, uv: [10, 10], xyz, xyz_object: xyz, part, placed: true }],
      target_part: part, landed_part: part, error_class: 'correct', semantic_kind: null, distance_m: 0, true_position: xyz,
      truth_source: 'spot', true_rank: 1 }],
    method: 'parts', frame: 'object', canonical: true, canonical_reason: 'both frames canonical', model_source: 'canonical',
    calibration: { file: null, pair_kind: 'different_model' } });
}

type DebugCw = { cw: { debug: { layer: () => { confirmState: string; labels: { text: string }[] } }; tel: { flush: () => Promise<void> } } };

test('live condition under the confirm technique: a geometry fallback asks too, and a step not flagged does not', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 } });
  const page = await ctx.newPage();
  const sid = await liveStudy(page, 'e2e-live-confirm-parts', 'confirm');
  const plan = (await planOf(page, 'e2e-live-confirm-parts')).blocks[0].steps;
  const target = await targetParts(page);
  const at = [await pointOn(page, plan[0].target_part), await pointOn(page, plan[1].target_part)];
  const runtime = await ctx.newPage();
  // method parts: step 1 is a geometry fallback the server flags, step 2 a confident match it does not flag
  let calls = 0;
  await runtime.route('**/api/transfer', (route) => {
    const k = calls++;
    return route.fulfill({ status: 200, contentType: 'application/json',
      body: cannedTransfer(plan[k].anchor_id, plan[k].target_part, at[k], k === 0 ? 'geometry' : 'match', k === 0) });
  });
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim&transfer=parts`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/2', { timeout: 60_000 });
  const layer = () => runtime.evaluate(() => {
    const l = (window as unknown as DebugCw).cw.debug.layer();
    return { state: l.confirmState, labels: l.labels.map((x) => x.text) };
  });
  expect(await layer()).toEqual({ state: 'asking', labels: [`Is this the ${target.label(plan[0].target_part)}?`] });

  await runtime.keyboard.press('n');
  await expect(runtime.locator('#status')).toContainText('step 2/2', { timeout: 60_000 });
  expect(await layer()).toEqual({ state: 'none', labels: [plan[1].text] });
  await runtime.evaluate(() => (window as unknown as DebugCw).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'step_start').length, { timeout: 20_000 }).toBe(2);
  const ev = await events(page, sid);
  const starts = ev.filter((e) => e.type === 'step_start');
  expect(starts.map((e) => [e.step, e.source, e.confirm_required])).toEqual([[0, 'geometry', true], [1, 'match', false]]);
  // one prompt, for the first step, after its step_start; none for the step that was not flagged
  const shown = ev.filter((e) => e.type === 'confirm_shown');
  expect(shown).toHaveLength(1);
  expect(shown[0]).toMatchObject({ block: 0, step: 0, rank: 1, part: plan[0].target_part });
  expect(ev.indexOf(shown[0])).toBeGreaterThan(ev.indexOf(starts[0]));
  expect(ev.indexOf(shown[0])).toBeLessThan(ev.indexOf(starts[1]));
  expect(calls).toBe(2);
  await ctx.close();
});

test('live condition: a placement that arrives after its step was completed is dropped', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 } });
  const page = await ctx.newPage();
  const sid = await liveStudy(page, 'e2e-live-stale', 'plain');
  const plan = (await planOf(page, 'e2e-live-stale')).blocks[0].steps;
  const at = [await pointOn(page, plan[0].target_part), await pointOn(page, plan[1].target_part)];
  const runtime = await ctx.newPage();
  // the answers are held until the test releases them, so the first one can arrive after its step was completed
  const held: (() => Promise<void>)[] = [];
  await runtime.route('**/api/transfer', (route) => {
    const k = held.length;
    held.push(() => route.fulfill({ status: 200, contentType: 'application/json',
      body: cannedTransfer(plan[k].anchor_id, plan[k].target_part, at[k], 'match', false) }));
  });
  const displays = displayMessages(page);
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect.poll(() => held.length, { timeout: 60_000 }).toBe(1);
  // step 1 is completed while its placement is still on its way: the runtime moves on to step 2
  await runtime.keyboard.press('n');
  await expect.poll(() => held.length, { timeout: 60_000 }).toBe(2);
  await held[0]();
  await runtime.waitForTimeout(1500);
  await held[1]();
  await expect(runtime.locator('#status')).toContainText('step 2/2', { timeout: 60_000 });
  const labels = () => runtime.evaluate(() => (window as unknown as DebugCw).cw.debug.layer().labels.map((x) => x.text));
  await expect.poll(labels, { timeout: 10_000 }).toEqual([plan[1].text]);
  await runtime.keyboard.press('n');
  await expect(runtime.locator('#overlay')).toContainText('Block finished');
  await runtime.evaluate(() => (window as unknown as DebugCw).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'block_end').length, { timeout: 20_000 }).toBe(1);
  const ev = (await events(page, sid)).filter((e) => e.type === 'step_start' || e.type === 'step_end');
  // step 1 ended before anything was shown for it: no step_start for it at all, and step 2 started once, before its end
  expect(ev.map((e) => [e.type, e.step])).toEqual([['step_end', 0], ['step_start', 1], ['step_end', 1]]);
  // and the console was never sent the stale step's display
  expect(displays.map((m) => m.step)).toEqual([1]);
  await ctx.close();
});

test('live condition: the participant is told when nothing was placed and when the request failed', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1000, height: 700 } });
  const page = await ctx.newPage();
  const sid = await liveStudy(page, 'e2e-live-message', 'plain');
  const plan = (await planOf(page, 'e2e-live-message')).blocks[0].steps;
  const target = await targetParts(page);
  // the server scores against the marked spot, whose part need not be the plan's: the message names the server's
  const other = target.parts.find((p) => p.id !== plan[0].target_part && p.name && p.name !== plan[0].part_name)!;
  const runtime = await ctx.newPage();
  // the pipeline is not run: the first request is answered "nothing placed", the second is refused
  let calls = 0;
  await runtime.route('**/api/transfer', (route) => {
    calls += 1;
    if (calls > 1) return route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'the export is stale' }) });
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      placements: [{ anchor_id: plan[0].anchor_id, ref_part: 0, region: -1, region_id: null, uv: null, xyz: null, xyz_object: null,
        confidence: 0, source: 'none', p_not_visible: 0.9, model_source: 'none', confirm_required: false, candidates: [],
        target_part: other.id, landed_part: null, error_class: 'missing', truth_source: 'spot', true_rank: null }],
      method: 'parts', frame: 'object', canonical: false, canonical_reason: 'forced off', model_source: 'none',
      calibration: { file: null, pair_kind: 'different_model' } }) });
  });
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/2', { timeout: 60_000 });
  const overlay = runtime.locator('#overlay');
  await expect(overlay).not.toHaveClass(/hidden/);
  await expect(overlay).toHaveText(`The system could not place this step. ${plan[0].text} (find the ${target.label(other.id)} yourself)`);
  await expect(page.locator('#truth')).toContainText(`true part: ${other.name} - nothing displayed`);
  await expect(page.locator('#truth')).toContainText('live placement: nothing placed - P(part not visible) 90%');

  await runtime.keyboard.press('n');
  await expect(runtime.locator('#status')).toContainText('step 2/2', { timeout: 60_000 });
  await expect(overlay).not.toHaveClass(/hidden/);
  await expect(overlay).toContainText('Live placement failed');
  await expect(overlay).toContainText('409');
  await expect(overlay).toContainText('the export is stale');
  await expect(page.locator('#truth')).toContainText('live placement: nothing placed (the request failed)');
  await expect(page.locator('#truth')).toContainText(`true part: ${plan[1].part_name} - nothing displayed`);
  expect(calls).toBe(2);

  await runtime.evaluate(() => (window as unknown as { cw: { tel: { flush: () => Promise<void> } } }).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'step_start').length, { timeout: 20_000 }).toBe(2);
  const starts = (await events(page, sid)).filter((e) => e.type === 'step_start');
  expect(starts[0]).toMatchObject({ live: true, source: 'none', error_class: 'missing', displayed_part: -1, target_part: other.id,
    target_name: other.name, scored_by: null });
  expect(starts[1]).toMatchObject({ live: true, source: 'error', error_class: 'missing', target_part: plan[1].target_part });
  expect(String(starts[1].error)).toContain('409');
  // completing the step takes the message away
  await runtime.keyboard.press('n');
  await expect(overlay).toContainText('Block finished');
  await ctx.close();
});
