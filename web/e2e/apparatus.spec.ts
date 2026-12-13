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
  const cfg = { title: 'e2e live', factor: 'anchoring', conditions: ['live'], tasks: ['espresso-shot@espresso/t1'],
    n_participants: 1, steps_per_block: 2 };
  expect((await page.request.post('/api/studies/e2e-live/plans', { data: { config: cfg } })).ok()).toBeTruthy();
  const sid = await newSession(page, 'P01', 'e2e-live');
  const runtime = await ctx.newPage();
  await runtime.goto(`/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await expect(runtime.locator('#status')).toContainText('ready', { timeout: 60_000 });
  await page.goto(`/?mode=console&session=${encodeURIComponent(sid)}`);
  await expect(page.locator('#presence')).toHaveText('runtime connected');
  await page.locator('[data-start="0"]').click();
  await expect(runtime.locator('#status')).toContainText('step 1/2', { timeout: 240_000 });
  await runtime.evaluate(() => (window as unknown as { cw: { tel: { flush: () => Promise<void> } } }).cw.tel.flush());
  await expect.poll(async () => (await events(page, sid)).filter((e) => e.type === 'step_start').length, { timeout: 20_000 }).toBe(1);
  const start = (await events(page, sid)).find((e) => e.type === 'step_start')!;
  expect(start.live).toBe(true);
  expect(['match', 'geometry', 'none']).toContain(start.source);
  expect(['correct', 'geometric', 'semantic', 'gross', 'missing']).toContain(start.error_class);
  await expect(page.locator('#truth')).toContainText(/true part|live step/);
  await ctx.close();
});
