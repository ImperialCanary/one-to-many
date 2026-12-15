// Screenshot every step of a baked one-block plan in the runtime's desktop simulation (GPU WebGL).
// Usage: node scripts/real/shot_real.js PLAN.json OUT_PREFIX [BASE]   (with `python -m cwar serve --data data --port 8771` running)
const fs = require('fs');
const path = require('path');
const { chromium } = require(path.join(__dirname, '..', '..', 'web', 'node_modules', 'playwright'));
const PLAN = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const OUT = process.argv[3];
const BASE = process.argv[4] || 'http://127.0.0.1:8771';
const ARGS = ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--force_high_performance_gpu'];
(async () => {
  const browser = await chromium.launch({ args: ARGS });
  const ctx = await browser.newContext({ viewport: { width: 1400, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  await ctx.route(`**/api/studies/${PLAN.study}/plans/${PLAN.participant}`, (r) =>
    r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(PLAN) }));
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  const res = await page.request.post(BASE + '/api/sessions', { data: { study: PLAN.study, participant: PLAN.participant, mode: 'demo', device: 'playwright' } });
  const sid = (await res.json()).session;
  await page.request.post(`${BASE}/api/sessions/${encodeURIComponent(sid)}/exclude`, { data: { exclude: true, reason: 'visual demo' } });
  await page.goto(`${BASE}/?mode=run&session=${encodeURIComponent(sid)}&sim`);
  await page.waitForFunction(() => document.querySelector('#status')?.textContent.includes('ready'), null, { timeout: 90000 });
  const renderer = await page.evaluate(() => {
    const gl = window.cw.app.renderer.getContext();
    const e = gl.getExtension('WEBGL_debug_renderer_info');
    return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : '?';
  });
  await page.evaluate(() => window.cw.channel.onMessage({ type: 'command', cmd: 'start_block', block: 0 }));
  const n = PLAN.blocks[0].steps.length;
  const shots = [];
  for (let k = 1; k <= n; k++) {
    if (k > 1) await page.keyboard.press('n');
    await page.waitForFunction((kk) => new RegExp(`block 1, step ${kk}/`).test(document.querySelector('#status').textContent), k, { timeout: 60000 });
    await page.waitForTimeout(1200);
    const file = `${OUT}_step${k}.png`;
    await page.screenshot({ path: file });
    const labels = await page.evaluate(() => {
      const layer = window.cw.app.objectRoot.children.find((q) => q.name === 'technique-layer');
      return layer ? layer.children.filter((c) => c.card).map((c) => c.text) : [];
    });
    shots.push({ step: k, file, status: await page.locator('#status').textContent(), labels });
  }
  console.log(JSON.stringify({ renderer, sid, shots, errors }, null, 1));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
