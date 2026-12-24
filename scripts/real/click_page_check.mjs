#!/usr/bin/env node
// Headless check of a click page (scripts/real/click_page.py): opens it from file://, clicks known frame pixels in
// every mode at several zoom levels, after pans, after a window resize and with a device scale factor other
// than 1, toggles hidden parts, undoes, reloads and restores, exports, and compares the exported clicks file
// with the one these actions must give. It also forces a canvas whose backing store is not the size of its box
// (a layout change that no observer reports) and clicks on it. Exits 0 when everything agrees, 1 on any
// difference, 2 on a usage error and 3 when Playwright or its browser is not available.
//
// Usage: node scripts/real/click_page_check.mjs PAGE.html [EXPECTED.json] [--dsf 1.5] [--save EXPORT.json]
//                                               [--save-partial PARTIAL.json] [--browser chromium|firefox|webkit]
//                                               [--channel msedge] [--verbose]
//
// --save writes the downloaded clicks file, which is complete: the reader (cwar.capture.annotate.validate_clicks)
// must accept it. --save-partial writes {"clicks", "refusals"}: the clicks when only spots are set, and what the
// page then says the reader refuses.
//
// The actions depend only on the page's configuration (frame size, steps, parts, frames), so EXPECTED.json
// can be written by another program; python/tests/test_click_page.py does that. Before every click the script
// also reads the colour the page shows under the pointer and compares it with the frame's own pixel, which
// ties "what the person sees under the crosshair" to "what is written to the file".
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const argv = process.argv.slice(2);
const opt = { dsf: 1.5, save: null, savePartial: null, browser: 'chromium', channel: null, verbose: false };
const files = [];
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--dsf') opt.dsf = Number(argv[++i]);
  else if (a === '--save') opt.save = argv[++i];
  else if (a === '--save-partial') opt.savePartial = argv[++i];
  else if (a === '--browser') opt.browser = argv[++i];
  else if (a === '--channel') opt.channel = argv[++i];
  else if (a === '--verbose') opt.verbose = true;
  else if (a.startsWith('--')) { console.error(`unknown option ${a}`); process.exit(2); }
  else files.push(a);
}
if (files.length < 1 || files.length > 2 || !(opt.dsf > 0)) {
  console.error('usage: node scripts/real/click_page_check.mjs PAGE.html [EXPECTED.json] [--dsf 1.5] [--save EXPORT.json]');
  process.exit(2);
}
const pageFile = path.resolve(files[0]);
if (!fs.existsSync(pageFile)) { console.error(`no such page: ${pageFile}`); process.exit(2); }
const expectedFile = files[1] ? JSON.parse(fs.readFileSync(files[1], 'utf8')) : null;

const here = path.dirname(fileURLToPath(import.meta.url));
let launcher;
try {
  const require = createRequire(path.join(here, '..', '..', 'web', 'package.json'));
  launcher = require('@playwright/test')[opt.browser];
  if (!launcher) throw new Error(`no browser type ${opt.browser}`);
} catch (e) {
  console.error(`Playwright is not available from web/node_modules: ${e.message}`);
  process.exit(3);
}

// The pixels that are clicked, as fractions of the frame; python/tests/test_click_page.py repeats them.
const FR = {
  spot0: [0.30, 0.40], spot0moved: [0.31, 0.42], check0: [0.52, 0.47], spotLast: [0.75, 0.20],
  partA1: [0.40, 0.60], partA0: [0.60, 0.30], partB0: [0.20, 0.80], partB1: [0.45, 0.55], part2A: [0.10, 0.90],
  part3: [0.35, 0.25],
};
const NOTES = 'checked by click_page_check', SPOT_NOTE = 'note of the check';

const started = Date.now();
const results = [];
const notes = [];
function check(name, ok, detail = '') {
  results.push({ name, ok: !!ok, detail });
  if (!ok) console.log(`FAIL  ${name}${detail ? ': ' + detail : ''}`);
  else if (opt.verbose) console.log(`ok    ${((Date.now() - started) / 1000).toFixed(1)} s  ${name}`);
}
const sortKeys = (x) => Array.isArray(x) ? x.map(sortKeys)
  : x && typeof x === 'object' ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, sortKeys(x[k])])) : x;
const same = (a, b) => JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));
function differences(a, b, at = '', out = []) {
  if (out.length >= 8) return out;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) out.push(`${at}: ${a.length} entries, expected ${b.length}`);
    for (let i = 0; i < Math.min(a.length, b.length); i++) differences(a[i], b[i], `${at}[${i}]`, out);
  } else if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
      if (!(k in a)) out.push(`${at}.${k}: missing, expected ${JSON.stringify(b[k])}`);
      else if (!(k in b)) out.push(`${at}.${k}: ${JSON.stringify(a[k])}, not expected`);
      else differences(a[k], b[k], `${at}.${k}`, out);
    }
  } else if (JSON.stringify(a) !== JSON.stringify(b)) out.push(`${at}: ${JSON.stringify(a)}, expected ${JSON.stringify(b)}`);
  return out;
}
const checkSame = (name, got, want) => check(name, same(got, want), same(got, want) ? '' : differences(got, want).join('; '));
// A clicks file without what the page may leave out or reorder: used for round trips of files the page did not write.
function normalised(c) {
  const ref = (r) => { const o = { frame: r.frame, px: r.px }; if (r.split) o.split = r.split; return o; };
  return {
    task: c.task, frame_size: c.frame_size,
    spots: (c.spots || []).map((s) => ({ step: s.step, part: s.part, ...ref(s), check: s.check ? ref(s.check) : null, note: s.note || '' }))
      .sort((a, b) => a.step - b.step),
    parts: (c.parts || []).filter((p) => (p.clicks || []).length)
      .map((p) => ({ name: p.name, concept: p.concept || '', clicks: p.clicks.map((k) => ({ ...ref(k), label: k.label })) }))
      .sort((a, b) => (a.name < b.name ? -1 : 1)),
    hidden: (c.hidden || []).filter((h) => (h.parts || []).length)
      .map((h) => ({ frame: h.frame, split: h.split || '', parts: h.parts })).sort((a, b) => (a.frame < b.frame ? -1 : 1)),
    notes: c.notes || '',
  };
}

let browser;
try {
  browser = await launcher.launch(opt.channel ? { channel: opt.channel } : {});
} catch (e) {
  console.error(`could not start ${opt.channel || opt.browser}: ${String(e.message).split('\n')[0]}`);
  process.exit(3);
}
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cw-click-check-'));
let exitCode = 1;
try {
  const url = pathToFileURL(pageFile).href;
  const contextOptions = { viewport: { width: 1280, height: 800 }, deviceScaleFactor: opt.dsf, acceptDownloads: true };
  const ctx = await browser.newContext(contextOptions);
  await ctx.setOffline(true);
  const page = await ctx.newPage();
  const pageErrors = [], requests = [], dialogs = [];
  const watch = (p) => {
    p.on('pageerror', (e) => pageErrors.push(e.message));
    p.on('console', (m) => { if (m.type() === 'error') pageErrors.push('console: ' + m.text()); });
    p.on('request', (r) => { const u = r.url(); if (!u.startsWith('data:') && !u.startsWith('blob:') && u !== url) requests.push(u); });
    p.on('dialog', (d) => { dialogs.push(d.type()); d.accept().catch(() => {}); });
  };
  watch(page);
  const ready = (p) => p.waitForSelector('body[data-ready="1"]', { state: 'attached', timeout: 60000 });
  const t0 = Date.now();
  await page.goto(url);
  await ready(page);
  const loadMs = Date.now() - t0;

  const config = await page.evaluate(() => JSON.parse(document.getElementById('cw-config').textContent));
  const [W, H] = config.frame_size;
  const steps = config.task.steps, frames = config.frames;
  const defs = [];
  for (const p of [...(config.task.parts || []), ...steps.map((s) => ({ name: s.part }))]) {
    if (!defs.some((d) => d.name === p.name)) defs.push({ name: p.name, concept: p.concept || '' });
  }
  // The page names a part by its label (the task's, else the name with spaces) and a photo by its stem.
  const labelOf = (name) => ((config.task.parts || []).find((p) => p.name === name) || {}).label || name.replace(/_/g, ' ');
  const stem = (name) => name.replace(/\.[^.]+$/, '');
  if (frames.length < 2) { console.error('the check needs a page with at least two frames'); process.exit(2); }
  const A = 0, B = 1;
  let HF = frames.findIndex((f) => f.split === 'heldout');
  if (HF === A || HF === B) { notes.push('the first held-out frame is one of the first two frames: hidden parts not checked'); HF = -1; }
  if (HF < 0) notes.push('no held-out frame to mark hidden parts on');
  const at = (f) => [Math.min(W - 1, Math.floor(W * f[0])), Math.min(H - 1, Math.floor(H * f[1]))];
  const ref = (i) => (frames[i].ambiguous ? { frame: frames[i].name, split: frames[i].split } : { frame: frames[i].name });
  const partOut = (d, clicks) => (d.concept ? { name: d.name, concept: d.concept, clicks } : { name: d.name, clicks });

  // What the actions below must give.
  const expected = { format: 'cw-clicks', version: 1, instance: config.instance, model: config.model, task: config.task.id,
    frame_size: [W, H], spots: [], parts: [], hidden: [], notes: NOTES };
  expected.spots.push({ step: 0, part: steps[0].part, ...ref(A), px: at(FR.spot0moved), check: { ...ref(B), px: at(FR.check0) }, note: SPOT_NOTE });
  if (steps.length >= 2) expected.spots.push({ step: 1, part: steps[1].part, ...ref(A), px: [0, 0], check: { ...ref(B), px: [W - 1, H - 1] } });
  if (steps.length >= 3) expected.spots.push({ step: steps.length - 1, part: steps[steps.length - 1].part, ...ref(B), px: at(FR.spotLast), check: null });
  expected.parts.push(partOut(defs[0], [
    { ...ref(A), px: at(FR.partA1), label: 1 }, { ...ref(A), px: at(FR.partA0), label: 0 },
    { ...ref(B), px: at(FR.partB0), label: 0 }, { ...ref(B), px: at(FR.partB1), label: 1 }]));
  if (defs.length >= 2) expected.parts.push(partOut(defs[1], [{ ...ref(A), px: at(FR.part2A), label: 1 }, { ...ref(B), px: [W - 1, 0], label: 1 }]));
  // The reader refuses a spot on a part that has no clicks, so every other part with a spot gets one click.
  const spotParts = [...new Set(expected.spots.map((sp) => sp.part))];
  const moreParts = spotParts.filter((name) => !expected.parts.some((p) => p.name === name));
  const morePx = (j) => { const px = at(FR.part3); return [Math.min(W - 1, px[0] + j), px[1]]; };
  moreParts.forEach((name, j) => expected.parts.push(partOut(defs.find((d) => d.name === name), [{ ...ref(A), px: morePx(j), label: 1 }])));
  if (HF >= 0) expected.hidden.push({ ...ref(HF), parts: [defs[0].name] });
  const inTask = new Set((config.task.parts || []).map((p) => p.name));
  const refusals = () => P.evaluate(() => window.cwClickPage.refusals());

  // ---- helpers ---------------------------------------------------------------------------------------------
  let P = page;
  const view = () => P.evaluate(() => window.cwClickPage.view());
  const clicks = () => P.evaluate(() => window.cwClickPage.clicks());
  const box = () => P.locator('#cw-overlay').boundingBox();
  const settle = () => P.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const imageReady = () => P.waitForFunction(() => window.cwClickPage.view().imageOk, null, { timeout: 30000 });
  async function posOf(px, fx = 0.5, fy = 0.5) {
    const v = await view(), r = await box();
    return { x: r.x + v.ox + (px[0] + fx) * v.scale, y: r.y + v.oy + (px[1] + fy) * v.scale, v, r };
  }
  const made = [];
  let pans = 0;
  async function drag(dx, dy) {
    const r = await box(), cx = r.x + r.width / 2, cy = r.y + r.height / 2;
    await P.mouse.move(cx, cy); await P.mouse.down();
    await P.mouse.move(cx + dx / 2, cy + dy / 2); await P.mouse.move(cx + dx, cy + dy); await P.mouse.up();
    pans += 1;
  }
  // Pan with the mouse until the pixel is well inside the canvas.
  async function bringIntoView(px) {
    for (let k = 0; k < 30; k++) {
      const p = await posOf(px), m = 36;
      const lim = (d, size) => Math.max(-(size / 2 - 12), Math.min(size / 2 - 12, d));
      let dx = p.x < p.r.x + m ? p.r.x + m + 24 - p.x : p.x > p.r.x + p.r.width - m ? p.r.x + p.r.width - m - 24 - p.x : 0;
      let dy = p.y < p.r.y + m ? p.r.y + m + 24 - p.y : p.y > p.r.y + p.r.height - m ? p.r.y + p.r.height - m - 24 - p.y : 0;
      if (!dx && !dy) return true;
      dx = lim(dx, p.r.width); dy = lim(dy, p.r.height);
      if (Math.hypot(dx, dy) < 10) { dx = dx < 0 ? -10 : 10; }
      await drag(dx, dy);
    }
    return false;
  }
  // The colour the page shows at the centre of a frame pixel, and the frame's own pixel there.
  const probe = (i, px) => P.evaluate(async ({ i, px }) => {
    const store = (window.__cwCheck = window.__cwCheck || { images: null, data: {} });
    if (!store.images) store.images = JSON.parse(document.getElementById('cw-images').textContent);
    const cfg = JSON.parse(document.getElementById('cw-config').textContent);
    const [w, h] = cfg.frame_size;
    if (!store.data[i]) {
      const img = new Image();
      img.src = store.images[i].image;
      await img.decode();
      const cv = document.createElement('canvas');
      cv.width = w; cv.height = h;
      const c = cv.getContext('2d', { willReadFrequently: true });
      c.drawImage(img, 0, 0);
      store.data[i] = c.getImageData(0, 0, w, h).data;
    }
    const d = store.data[i];
    const get = (u, v) => [d[4 * (v * w + u)], d[4 * (v * w + u) + 1], d[4 * (v * w + u) + 2]];
    const native = get(px[0], px[1]);
    let distinct = true;
    for (let dv = -1; dv <= 1; dv++) for (let du = -1; du <= 1; du++) {
      const u = px[0] + du, v = px[1] + dv;
      if ((du || dv) && u >= 0 && u < w && v >= 0 && v < h && String(get(u, v)) === String(native)) distinct = false;
    }
    const vw = window.cwClickPage.view(), cv = document.getElementById('cw-image');
    const x = Math.floor((vw.ox + (px[0] + 0.5) * vw.scale) * vw.kx), y = Math.floor((vw.oy + (px[1] + 0.5) * vw.scale) * vw.ky);
    const s = cv.getContext('2d').getImageData(x, y, 1, 1).data;
    return { native, shown: [s[0], s[1], s[2]], distinct, smooth: vw.smooth, frame: vw.frame };
  }, { i, px });
  async function clickPixel(i, px, o = {}) {
    const what = `${o.what || 'click'} at (${px}) in ${frames[i].name}`;
    await imageReady();
    check(`${what}: pixel can be brought into view`, await bringIntoView(px));
    const p = await posOf(px, o.fx ?? 0.5, o.fy ?? 0.5);
    await P.mouse.move(p.x, p.y);
    const readout = await P.locator('#cw-cursor').textContent();
    check(`${what}: readout under the pointer`, readout === `pixel ${px[0]}, ${px[1]}`, `"${readout}"`);
    const c = await probe(i, px);
    check(`${what}: the page shows frame ${i}`, c.frame === i, `shows ${c.frame}`);
    const off = Math.max(...c.native.map((x, k) => Math.abs(x - c.shown[k])));
    // Without smoothing the canvas shows the frame's own pixel; with smoothing (low zoom) it shows a blend of neighbours.
    check(`${what}: colour under the pointer is the frame's pixel`, c.smooth ? off <= 24 : off === 0, `frame ${c.native}, shown ${c.shown}`);
    if (o.shift) await P.keyboard.down('Shift');
    await P.mouse.down({ button: o.button || 'left' });
    await P.mouse.up({ button: o.button || 'left' });
    if (o.shift) await P.keyboard.up('Shift');
    made.push({ scale: p.v.scale * p.v.kx, exact: !c.smooth, distinct: c.distinct && !c.smooth, dsf: p.v.kx });
  }
  async function zoomByWheel(minDeviceScale) {
    const r = await box();
    await P.mouse.move(r.x + r.width / 2, r.y + r.height / 2);
    for (let k = 0; k < 60; k++) {
      const v = await view();
      if (v.scale * v.kx >= minDeviceScale) return;
      await P.mouse.wheel(0, -100);
    }
  }
  async function goByKeys(i) {
    for (let k = 0; k < frames.length + 2; k++) {
      const v = await view();
      if (v.frame === i) break;
      await P.keyboard.press(v.frame < i ? 'ArrowRight' : 'ArrowLeft');
    }
    check(`arrow keys reach frame ${i}`, (await view()).frame === i);
    await imageReady();
  }
  async function goByThumb(i) {
    await P.locator('#cw-thumbs .thumb').nth(i).click();
    check(`thumbnail ${i} shows frame ${i}`, (await view()).frame === i);
    await imageReady();
  }
  const dialogButton = (label) => P.locator('#cw-dialog-buttons button', { hasText: label });
  async function loadByText(obj, replace = true) {
    await P.locator('#cw-show-json').click();
    await P.locator('#cw-json-text').fill(JSON.stringify(obj));
    await P.locator('#cw-json-load').click();
    await settle();
    if (await P.locator('#cw-dialog').isVisible()) await dialogButton(replace ? 'Replace' : 'Cancel').click();
    await settle();
  }
  const emptyFile = { format: 'cw-clicks', version: 1, instance: config.instance, model: config.model, task: config.task.id,
    frame_size: [W, H], spots: [], parts: [], hidden: [] };

  // ---- 1. the page as opened -----------------------------------------------------------------------------------
  check('the page opens without script errors', pageErrors.length === 0, pageErrors.join(' | '));
  check('no saved-work dialog in a fresh browser', !(await page.locator('#cw-dialog').isVisible()));
  check('thumbnails show every frame with its split', await page.locator('#cw-thumbs .thumb').count() === frames.length &&
    await page.locator('#cw-thumbs .thumb .split').count() === frames.length);
  check('the rule is shown', (await page.locator('#cw-rule-text').textContent()).length > 0);
  // The angle under a thumbnail: green only up to 45 degrees, where a round part still passes the reader's depth test
  const kinds = await page.evaluate(() => [10, 17, 30, 45, 50, 75, 80].map((d) => window.cwClickPage.angleKind(d)));
  check('angle words: too close, just, good up to 45, wide to 75, far beyond',
    same(kinds, ['bad', 'near', 'good', 'good', 'wide', 'wide', 'far']), JSON.stringify(kinds));
  check('the guide says the depth is checked only by annotate_instance.py',
    /annotate_instance\.py also checks the depth/.test(await page.locator('#cw-guide').textContent()));
  check('the checklist lists every step and part', await page.locator('#cw-steps li').count() === steps.length &&
    await page.locator('#cw-parts li').count() >= defs.length);
  const initial = await clicks();
  if (config.clicks) checkSame('clicks the page was built with come out unchanged', normalised(initial), normalised(config.clicks));
  await page.evaluate(() => { window.__cwMenu = []; window.addEventListener('contextmenu', (e) => window.__cwMenu.push(e.defaultPrevented)); });
  await loadByText(emptyFile);
  checkSame('loading an empty clicks file empties the page', await clicks(), emptyFile);

  // ---- 2. spots: fit zoom, button zoom, wheel zoom with a pan, corners, sub-pixel offsets -----------------------------
  await page.keyboard.press('1');
  check('digit 1 selects step 1 in Spot mode', (await view()).mode === 'spot' && (await view()).step === 0);
  const fitScale = (await view()).scale;
  await clickPixel(A, at(FR.spot0), { what: 'spot of step 1 at fit zoom' });
  await goByKeys(B);
  await page.locator('#cw-zoom-in').click(); await page.locator('#cw-zoom-in').click();
  check('the zoom buttons zoom in', (await view()).scale > fitScale * 2);
  await clickPixel(B, at(FR.check0), { what: 'second view of step 1 after two zoom steps' });
  checkSame('a click in another frame becomes the second view', (await clicks()).spots[0],
    { step: 0, part: steps[0].part, ...ref(A), px: at(FR.spot0), check: { ...ref(B), px: at(FR.check0) } });
  // The person is on the second-angle photo now: the depth note is said there too, not only in the spot's own photo.
  // A click the page already predicts to fail gets that trouble instead, and no note.
  await settle();
  const onCheck = { msg: await page.locator('#cw-msg').textContent(), next: await page.locator('#cw-nextstep').textContent() };
  const troubled = /will not pass the check/.test(onCheck.next);
  check('after a second-angle click, the status and the next step say that only annotate_instance.py checks the depth',
    troubled ? / But /.test(onCheck.msg) && !/checks the depth/.test(onCheck.msg + onCheck.next)
      : /Only annotate_instance\.py checks the depth/.test(onCheck.msg) && /annotate_instance\.py also checks the depth/.test(onCheck.next),
    JSON.stringify(onCheck));
  notes.push(troubled ? 'second-angle click: the page predicts it fails, so the trouble is shown and no depth note'
    : 'second-angle click: the depth note is shown in the status and the next step');
  await goByKeys(A);
  check('a new frame starts at fit zoom', Math.abs((await view()).scale - fitScale) < 1e-9);
  await zoomByWheel(8);
  check('the wheel zooms in', (await view()).scale * (await view()).kx >= 8);
  const before = await view();
  await drag(-60, 40);
  const after = await view();
  check('dragging pans the frame and does not click', Math.abs(after.ox - before.ox + 60) < 1.5 && Math.abs(after.oy - before.oy - 40) < 1.5 &&
    same((await clicks()).spots[0].px, at(FR.spot0)), `moved by ${after.ox - before.ox}, ${after.oy - before.oy}`);
  await clickPixel(A, at(FR.spot0moved), { what: 'moved spot of step 1, zoomed and panned, near the pixel\'s far corner', fx: 0.95, fy: 0.95 });
  checkSame('a click in the spot\'s own frame moves the spot', (await clicks()).spots[0],
    { step: 0, part: steps[0].part, ...ref(A), px: at(FR.spot0moved), check: { ...ref(B), px: at(FR.check0) } });
  if (steps.length >= 2) {
    await page.keyboard.press('2');
    await clickPixel(A, [0, 0], { what: 'spot of step 2 on the first pixel, near its near corner', fx: 0.05, fy: 0.05 });
    await page.locator('#cw-keep').check();
    const kept = (await view()).scale;
    await goByKeys(B);
    check('"keep the zoom when changing photo" keeps the zoom', Math.abs((await view()).scale - kept) < 1e-9);
    await clickPixel(B, [W - 1, H - 1], { what: 'second view of step 2 on the last pixel', fx: 0.95, fy: 0.95 });
  }
  if (steps.length >= 3) {
    await page.locator(`#cw-steps li[data-step="${steps.length - 1}"] .txt`).click();
    check('a click on a step selects it', (await view()).step === steps.length - 1);
    await goByKeys(B);
    await page.keyboard.press('f');
    await clickPixel(B, at(FR.spotLast), { what: 'spot of the last step at fit zoom' });
  }

  const partial = { clicks: await clicks(), refusals: await refusals() };
  check('with spots only, the page lists every part that has a spot and no clicks as refused by the reader',
    partial.refusals.length === spotParts.length && spotParts.every((name) => partial.refusals.some((t) => t.startsWith('The ' + labelOf(name) + ' has a spot but no clicks'))) &&
    await page.locator('#cw-todo li').count() === spotParts.length, JSON.stringify(partial.refusals));
  if (opt.savePartial) fs.writeFileSync(opt.savePartial, JSON.stringify(partial, null, 1) + '\n');

  // ---- 3. part clicks: on, not on (Shift and right button), after a window resize ------------------------------------
  await page.keyboard.press('p');
  await page.keyboard.press('1');
  check('P and digit 1 select the first part in Part mode', (await view()).mode === 'part' && (await view()).part === defs[0].name);
  await goByThumb(A);
  await page.keyboard.press('f');
  await clickPixel(A, at(FR.partA1), { what: 'part click at fit zoom' });
  await zoomByWheel(5);
  await clickPixel(A, at(FR.partA0), { what: 'Shift+click (not on the part), zoomed', shift: true });
  await goByKeys(B);
  await drag(35, -45);
  await clickPixel(B, at(FR.partB0), { what: 'right button (not on the part), zoomed and panned', button: 'right' });
  check('the context menu is suppressed on the frame', same(await page.evaluate(() => window.__cwMenu), [true]),
    JSON.stringify(await page.evaluate(() => window.__cwMenu)));
  await page.setViewportSize({ width: 1000, height: 640 });
  await settle();
  await clickPixel(B, at(FR.partB1), { what: 'part click after the window was resized', fx: 0.3, fy: 0.7 });
  if (defs.length >= 2) {
    await page.locator(`#cw-parts li[data-part="${defs[1].name}"] .txt`).click();
    check('a click on a part selects it', (await view()).part === defs[1].name);
    await goByKeys(A);
    await clickPixel(A, at(FR.part2A), { what: 'second part' });
    await page.locator('#cw-keep').uncheck();
    await goByKeys(B);
    await page.locator('#cw-100').click();
    await clickPixel(B, [W - 1, 0], { what: 'second part on the top-right pixel at 100%' });
  }
  for (const [j, name] of moreParts.entries()) {
    await page.locator(`#cw-parts li[data-part="${name}"] .txt`).click();
    await goByKeys(A);
    await clickPixel(A, morePx(j), { what: `click on ${name}, which has a spot` });
  }
  if (moreParts.length) await goByKeys(B);
  await page.setViewportSize({ width: 1280, height: 800 });
  await settle();

  // ---- 4. undo and delete ------------------------------------------------------------------------------------
  const kept = await clicks();
  await clickPixel(B, at([0.5, 0.5]), { what: 'click to undo with Z' });
  check('the extra click is recorded', !same(await clicks(), kept));
  await page.keyboard.press('z');
  checkSame('Z undoes the last click', await clicks(), kept);
  await clickPixel(B, at([0.55, 0.5]), { what: 'click to undo with Delete' });
  await page.keyboard.press('Delete');
  checkSame('Delete undoes the last click', await clicks(), kept);
  const extra = at([0.66, 0.66]);
  await clickPixel(B, extra, { what: 'click to delete from the list' });
  await page.locator('#cw-list li', { hasText: `(${extra[0]}, ${extra[1]})` }).locator('button.del').click();
  checkSame('a click can be deleted from the list', await clicks(), kept);
  await clickPixel(B, extra, { what: 'click to undo with the button' });
  await page.locator('#cw-undo').click();
  checkSame('the Undo button undoes the last click', await clicks(), kept);

  // ---- 5. hidden parts and their warnings --------------------------------------------------------------------------
  if (HF >= 0) {
    await goByKeys(A);
    check('no hidden boxes on a training frame', await page.locator('#cw-hidden input').count() === 0);
    await goByThumb(HF);
    await page.keyboard.press('h');
    check('H switches to Hidden mode', (await view()).mode === 'hidden');
    const hide = (name) => page.locator(`#cw-hidden input[data-hide="${name}"]`);
    await hide(defs[0].name).check();
    if (defs.length >= 2) {
      await hide(defs[1].name).check();
      await hide(defs[1].name).uncheck();
      await page.keyboard.press('z');
      checkSame('undo brings a hidden mark back', (await clicks()).hidden, [{ ...ref(HF), parts: [defs[0].name, defs[1].name] }]);
      await hide(defs[1].name).uncheck();
    }
    checkSame('hidden parts of the held-out frame', (await clicks()).hidden, [{ ...ref(HF), parts: [defs[0].name] }]);
    const hiddenState = await clicks();
    const r = await box();
    await page.mouse.click(r.x + r.width / 2, r.y + r.height / 2);
    checkSame('a click on the frame does nothing in Hidden mode', await clicks(), hiddenState);
    await page.keyboard.press('p'); await page.keyboard.press('1');
    await clickPixel(HF, at([0.5, 0.5]), { what: 'click on a part that is marked hidden' });
    check('a click on a hidden part is kept and raises a warning', !same(await clicks(), hiddenState) &&
      await page.locator('#cw-warning').isVisible() && /hidden/.test(await page.locator('#cw-warning').textContent()) &&
      await page.locator('#cw-conflicts li').count() === 1);
    await page.keyboard.press('z');
    check('undo removes the click and the warning', same(await clicks(), hiddenState) && !(await page.locator('#cw-warning').isVisible()) &&
      await page.locator('#cw-conflicts li').count() === 0);
    const k = steps.findIndex((s) => s.part === defs[0].name);
    if (k >= 0) {
      await page.locator(`#cw-steps li[data-step="${k}"] .txt`).click();
      await clickPixel(HF, at([0.4, 0.4]), { what: 'spot on a frame where its part is marked hidden' });
      check('a spot on a hidden part raises a warning', await page.locator('#cw-warning').isVisible() && await page.locator('#cw-conflicts li').count() === 1);
      await page.keyboard.press('z');
      checkSame('undo removes that spot', await clicks(), hiddenState);
    }
  }

  // ---- 6. notes, Escape ------------------------------------------------------------------------------------------
  await page.locator('#cw-notes').fill(NOTES);
  await page.locator('#cw-notes').blur();
  await page.locator('#cw-steps li[data-step="0"] .txt').click();
  await page.locator('#cw-steps input[data-note="0"]').fill(SPOT_NOTE);
  await page.locator('#cw-steps input[data-note="0"]').blur();
  const done = await clicks();
  checkSame('the page holds the expected clicks', done, expected);
  const wantRefused = expected.parts.filter((p) => !inTask.has(p.name) && !p.concept).length;
  check('nothing is left that the reader refuses', (await refusals()).length === wantRefused, JSON.stringify(await refusals()));
  await page.keyboard.press('Escape');
  check('Escape selects nothing', (await view()).step === null && (await view()).part === null);
  const r0 = await box();
  await page.mouse.click(r0.x + r0.width / 2, r0.y + r0.height / 2);
  checkSame('with nothing selected a click does nothing', await clicks(), done);

  // ---- 7. autosave, reload, restore ----------------------------------------------------------------------------------
  const saved = await page.evaluate((k) => JSON.parse(localStorage.getItem(k) || 'null'), config.storage_key);
  checkSame('every change is autosaved in the browser', saved && saved.clicks, done);
  check('the page knows there are changes that were not downloaded', (await view()).dirty === true);
  // Text that is typed and still has the focus when the page is left: it is committed only when the field loses the focus.
  const TYPED = NOTES + ', and typed just before leaving';
  await page.locator('#cw-notes').fill(TYPED);
  const left = { ...done, notes: TYPED };
  let n = dialogs.length;
  await page.reload();
  await ready(page);
  check('leaving with changes that were not downloaded asks first', dialogs.slice(n).includes('beforeunload'), `dialogs: ${dialogs.slice(n)}`);
  // The page starts from the clicks it was built with; it asks only when the saved work differs from them.
  const mustChoose = !same(left, initial);
  check(mustChoose ? 'after a reload the page says that saved work was found' : 'no saved-work dialog when the saved clicks are the page\'s own',
    await page.locator('#cw-dialog').isVisible() === mustChoose &&
    (!mustChoose || /Saved work found/.test(await page.locator('#cw-dialog-title').textContent())));
  checkSame('the saved work, with the text typed just before leaving, is not overwritten while the choice is open',
    (await page.evaluate((k) => JSON.parse(localStorage.getItem(k) || 'null'), config.storage_key) || {}).clicks, left);
  if (mustChoose) await dialogButton('Restore').click();
  checkSame(mustChoose ? 'restoring brings every click back, and the text typed just before leaving' : 'the page shows the same clicks after the reload',
    await clicks(), left);
  await page.locator('#cw-notes').fill(NOTES); await page.locator('#cw-notes').blur();
  checkSame('the notes can be changed back', await clicks(), done);

  // ---- 8. export -----------------------------------------------------------------------------------------------
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 15000 }), page.locator('#cw-download').click()]);
  const exportPath = path.join(tmp, 'export.json');
  await dl.saveAs(exportPath);
  const exported = JSON.parse(fs.readFileSync(exportPath, 'utf8'));
  check('the download is named after the instance', /^clicks_.+\.json$/.test(dl.suggestedFilename()), dl.suggestedFilename());
  checkSame('the downloaded file is exactly the expected clicks file', exported, expected);
  if (expectedFile) checkSame('the downloaded file is exactly EXPECTED.json', exported, expectedFile);
  if (opt.save) fs.writeFileSync(opt.save, JSON.stringify(exported, null, 1) + '\n');
  check('after the download nothing is unsaved', (await view()).dirty === false);
  await page.locator('#cw-show-json').click();
  checkSame('"Show as text" shows the same file', JSON.parse(await page.locator('#cw-json-text').inputValue()), expected);
  await page.keyboard.press('Escape');
  check('Escape closes the JSON box', !(await page.locator('#cw-json').isVisible()));
  try {
    await ctx.grantPermissions(['clipboard-read', 'clipboard-write']);
    await page.locator('#cw-copy').click();
    await settle();
    const text = await page.evaluate(() => navigator.clipboard.readText());
    checkSame('"Copy as text" puts the same file on the clipboard', JSON.parse(text), expected);
  } catch (e) {
    notes.push(`the clipboard could not be read back in this browser (${String(e.message).split('\n')[0]}): "Copy as text" not checked`);
    if (await page.locator('#cw-json').isVisible()) await page.locator('#cw-json-close').click();
  }
  n = dialogs.length;
  await page.reload();
  await ready(page);
  check('leaving after the download does not ask', !dialogs.slice(n).includes('beforeunload'));
  const startOver = !same(done, initial);
  if (!startOver) notes.push('the page was built with exactly the clicks this check makes: "Start from" and the backup were not checked');
  if (startOver) {
    await dialogButton('Start from').click();
    checkSame('"Start from" starts from the clicks the page was built with', await clicks(), initial);
    await page.keyboard.press('p'); await page.keyboard.press('1');
    await clickPixel(A, at([0.5, 0.5]), { what: 'first change after starting over' });
    const backup = await page.evaluate((k) => JSON.parse(localStorage.getItem(k + ':backup') || 'null'), config.storage_key);
    checkSame('starting over keeps the earlier work as a backup', backup && backup.clicks, done);
  }

  // ---- 9. resume from a file in another browser profile; files that must be refused or passed through -------------
  const ctx2 = await browser.newContext(contextOptions);
  await ctx2.setOffline(true);
  const page2 = await ctx2.newPage();
  watch(page2);
  P = page2;
  await page2.goto(url);
  await ready(page2);
  await page2.setInputFiles('#cw-file', exportPath);
  await page2.waitForFunction(() => !document.getElementById('cw-dialog').hidden || /^(Loaded|The clicks in)/.test(document.getElementById('cw-msg').textContent), null, { timeout: 15000 }).catch(() => {});
  if (await page2.locator('#cw-dialog').isVisible()) await dialogButton('Replace').click();
  await settle();
  checkSame('"Open a clicks file" resumes from the downloaded file', await clicks(), expected);
  check('a file loaded unchanged is not unsaved work', (await view()).dirty === false);
  await loadByText({ ...expected, frame_size: [W + 1, H] });
  check('a file for another frame size is refused', await page2.locator('#cw-notice.error').isVisible() && same(await clicks(), expected));
  await loadByText({ ...expected, task: config.task.id + '-other' });
  check('a file for another task is refused', await page2.locator('#cw-notice.error').isVisible() && same(await clicks(), expected));
  await loadByText({ ...expected, instance: config.instance + '-other' }, false);
  check('a file of another instance is not loaded without a confirmation', same(await clicks(), expected));
  const foreign = { ...emptyFile,
    spots: [{ step: 0, part: steps[0].part, frame: 'not-on-this-page.png', px: [1, 2], check: { frame: 'nor-this.png', split: 'heldout', px: [3, 4] } }],
    parts: [partOut(defs[0], [{ frame: 'not-on-this-page.png', px: [5, 6], label: 0 }])],
    hidden: [{ frame: 'nor-this.png', split: 'heldout', parts: [defs[0].name] }] };
  await loadByText(foreign);
  checkSame('clicks on frames that are not on the page are kept and exported unchanged', await clicks(), foreign);
  await loadByText({ ...emptyFile, spots: [{ step: 0, part: steps[0].part, frame: frames[A].name, px: [W, 0], check: null },
    { step: 0, part: steps[0].part, frame: frames[A].name, px: [1.5, 2], check: null }, { step: steps.length, part: 'x', frame: frames[A].name, px: [0, 0], check: null }] });
  check('entries with a pixel outside the frame, a fractional pixel or an unknown step are skipped and listed',
    (await clicks()).spots.length === 0 && await page2.locator('#cw-notice li').count() === 3);
  const onTrain = { ...emptyFile, parts: [partOut(defs[0], [{ ...ref(A), px: [2, 3], label: 1 }])],
    hidden: [{ ...ref(A), parts: [defs[0].name] }, { frame: 'nor-this.png', split: 'heldout', parts: [defs[0].name] },
      { frame: 'nor-this.png', split: 'heldout', parts: [defs[0].name, 'another'] }] };
  await loadByText(onTrain);
  checkSame('a frame listed twice under "hidden" becomes one entry, and the page says so', [(await clicks()).hidden, await page2.locator('#cw-notice li').count()],
    [[onTrain.hidden[0], { frame: 'nor-this.png', split: 'heldout', parts: [defs[0].name, 'another'] }], 2]);   // the merge, and the entry that is on no frame of the page
  check('a part marked hidden in a training frame is listed as refused by the reader',
    (await refusals()).some((t) => t.startsWith('Photo ' + stem(frames[A].name) + ' is a scan photo')), JSON.stringify(await refusals()));
  await ctx2.close();

  // ---- 10. a canvas whose backing store is not the size of its box; texts that must not resize the frame ------------
  // The box of the canvas changes size there and back within one task, with a draw in between: no observer
  // reports that, and the backing store keeps the size in between, so the picture is shown stretched.
  P = page;
  const squeeze = (px) => page.evaluate(({ px }) => {
    const cv = document.getElementById('cw-overlay'), api = window.cwClickPage;
    const sizes = () => {
      const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
      return { backing: [cv.width, cv.height], want: [Math.max(1, Math.round(r.width * d)), Math.max(1, Math.round(r.height * d))] };
    };
    const ok = (z) => z.backing[0] === z.want[0] && z.backing[1] === z.want[1];
    const before = sizes();
    const block = document.createElement('div');
    block.style.height = '97px';
    document.querySelector('header').append(block);
    window.dispatchEvent(new Event('resize'));
    block.remove();
    const after = sizes();
    let clicks = null;
    if (px) {   // a click, before the page gets any chance to look at its layout, on the place where the pixel is shown
      const v = api.view(), r = cv.getBoundingClientRect();
      const x = r.left + (v.ox + (px[0] + 0.5) * v.scale) * r.width / v.width, y = r.top + (v.oy + (px[1] + 0.5) * v.scale) * r.height / v.height;
      for (const type of ['pointerdown', 'pointerup']) {
        cv.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 7, isPrimary: true, bubbles: true, cancelable: true }));
      }
      clicks = api.clicks();
    }
    return { before: ok(before), squeezed: !ok(after), sizes: { before, after }, clicks };
  }, { px });
  const sized = () => page.evaluate(() => {
    const cv = document.getElementById('cw-overlay'), r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    return cv.width === Math.max(1, Math.round(r.width * d)) && cv.height === Math.max(1, Math.round(r.height * d));
  });
  const lastOf = (c, name) => { const p = c.parts.find((q) => q.name === name); return p ? p.clicks[p.clicks.length - 1] : null; };
  await page.keyboard.press('p'); await page.keyboard.press('1');
  await goByKeys(A);
  await page.keyboard.press('f');
  await settle();
  const base = await clicks();
  const target = at([0.37, 0.71]);
  const sq = await squeeze(target);
  check('the check can squeeze the canvas (its box changes size there and back around a draw)', sq.before && sq.squeezed, JSON.stringify(sq.sizes));
  checkSame('a click on a squeezed canvas is the pixel that is shown under the pointer', sq.clicks && lastOf(sq.clicks, defs[0].name), { ...ref(A), px: target, label: 1 });
  await settle();
  check('the backing store has the size of the canvas box again by the next paint', await sized());
  await page.keyboard.press('z');
  await squeeze(null);
  await settle();
  await clickPixel(A, at([0.63, 0.29]), { what: 'click after a squeeze was put right' });
  await page.keyboard.press('z');
  await page.keyboard.press('f');
  await squeeze(null);
  const r1 = await box();
  await page.mouse.move(r1.x + r1.width / 2, r1.y + r1.height / 2);
  check('moving the pointer over a squeezed canvas puts it right at once', await sized());
  const statusHeight = () => page.evaluate(() => document.getElementById('cw-status').getBoundingClientRect().height);
  await page.setViewportSize({ width: 760, height: 620 });
  await settle();
  const heights = [await statusHeight()];
  await clickPixel(A, at([0.5, 0.31]), { what: 'click in a narrow window' });
  heights.push(await statusHeight());
  await page.keyboard.press('z');
  heights.push(await statusHeight());
  check('a message does not change the height of the status bar, so the frame keeps its place', heights.every((h) => h === heights[0]), heights.join(', '));
  check('the backing store has the size of the canvas box after a click and an undo in a narrow window', await sized());
  await page.setViewportSize({ width: 1280, height: 800 });
  await settle();
  checkSame('the squeezes and their clicks left nothing behind', await clicks(), base);

  // ---- 11. an extra part: the reader needs its concept, and one label per pixel -----------------------------------------
  await page.locator('#cw-newpart').fill('extra part');
  await page.locator('#cw-addpart-go').click();
  check('an extra part without a concept is not added', await page.locator('#cw-parts li[data-part="extra_part"]').count() === 0 &&
    await page.locator('#cw-msg.bad').count() === 1);
  await page.locator('#cw-newconcept').fill('button');
  await page.locator('#cw-addpart-go').click();
  check('with a concept it is added and selected', await page.locator('#cw-parts li[data-part="extra_part"]').count() === 1 &&
    (await view()).part === 'extra_part' && (await view()).mode === 'part');
  await page.locator('#cw-parts li[data-part="extra_part"] .txt').click();
  const twice = at([0.44, 0.36]);
  await clickPixel(A, twice, { what: 'click on the extra part' });
  await clickPixel(A, twice, { what: 'the same pixel again, as not on the part', shift: true });
  checkSame('a pixel clicked on and then not on a part holds one click, with the last label',
    (await clicks()).parts.find((p) => p.name === 'extra_part'), { name: 'extra_part', concept: 'button', clicks: [{ ...ref(A), px: twice, label: 0 }] });
  check('a part with only clicks that are not on it is listed as refused by the reader',
    (await refusals()).some((t) => t.startsWith('Every click on the extra part says "not the part"')), JSON.stringify(await refusals()));
  for (let k = 0; k < 3; k++) await page.keyboard.press('z');
  checkSame('undo takes the extra part and its clicks back', await clicks(), base);

  check('no script error during the whole run', pageErrors.length === 0, pageErrors.join(' | '));
  check('the page made no request to anything but itself', requests.length === 0, requests.slice(0, 3).join(' '));

  // ---- report ------------------------------------------------------------------------------------------------
  const failed = results.filter((r) => !r.ok);
  const scales = made.map((m) => m.scale);
  console.log(`click page check: ${path.basename(pageFile)}, ${frames.length} frames of ${W} x ${H}, ${steps.length} steps, ${defs.length} parts, ` +
    `${opt.channel || opt.browser}, device scale factor ${opt.dsf}, loaded in ${loadMs} ms`);
  console.log(`  ${made.length} clicks at ${scales.length ? Math.min(...scales).toFixed(2) : 0} to ${scales.length ? Math.max(...scales).toFixed(2) : 0} screen pixels per frame pixel, ` +
    `${pans} pans; ${made.filter((m) => m.exact).length} checked against the frame's exact colour, ` +
    `${made.filter((m) => m.distinct).length} of them on a pixel that differs from all its neighbours`);
  for (const t of notes) console.log(`  note: ${t}`);
  console.log(`  ${results.length - failed.length} of ${results.length} checks passed` + (failed.length ? `, ${failed.length} FAILED` : ''));
  exitCode = failed.length ? 1 : 0;
} catch (e) {
  console.log(`FAIL  the check stopped: ${e.stack || e}`);
  for (const r of results.filter((x) => !x.ok)) console.log(`      earlier: ${r.name}`);
  exitCode = 1;
} finally {
  await browser.close().catch(() => {});
  fs.rmSync(tmp, { recursive: true, force: true });
}
process.exit(exitCode);
