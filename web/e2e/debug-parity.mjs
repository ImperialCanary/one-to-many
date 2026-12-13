// Debug helper (not a test): renders one capture frame of a reference splat in the browser with the
// frame's camera and writes the WebGL image next to the Python-rendered frame for visual comparison.
// Usage (server running on 8765):  node e2e/debug-parity.mjs <outdir> [instance] [frame index]
import { writeFileSync } from 'node:fs';
import { chromium } from '@playwright/test';

const out = process.argv[2] ?? '.';
const inst = process.argv[3] ?? 'espresso/ref';
const idx = Number(process.argv[4] ?? 3);
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
page.on('console', (m) => console.log('[page]', m.text()));
await page.goto(`http://127.0.0.1:8765/?mode=author&instance=${inst}&guidance=parity-debug`);
await page.waitForSelector('body[data-ready="1"]', { timeout: 60000 });
const frames = await (await page.request.get(`http://127.0.0.1:8765/api/instances/${inst}/frames`)).json();
const f = frames[idx];
const urls = await page.evaluate(async ({ frame, inst }) => {
  const cw = window.cw;
  const app = cw.app;
  app.scene.traverse((o) => {
    if (o !== app.scene && o !== app.objectRoot && o !== cw.splat && !o.isLight) o.visible = false;
  });
  cw.splat.visible = true;
  cw.splat.clearTints();
  app.scene.background = new app.scene.background.constructor(1, 1, 1);
  const w = frame.width, h = frame.height;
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
  await new Promise((r) => setTimeout(r, 800));
  app.renderer.render(app.scene, cam);
  console.log('camera', JSON.stringify(cam.position), JSON.stringify(cam.quaternion), 'fov', cam.fov, 'canvas', app.renderer.domElement.width, app.renderer.domElement.height);
  return { gl: app.renderer.domElement.toDataURL('image/png'), ref: `/api/instances/${inst}/frames/${frame.name}` };
}, { frame: f, inst });
writeFileSync(`${out}/webgl.png`, Buffer.from(urls.gl.split(',')[1], 'base64'));
const ref = await page.request.get(`http://127.0.0.1:8765${urls.ref}`);
writeFileSync(`${out}/python.png`, await ref.body());
console.log('frame', f.name, f.width, f.height, 'written to', out);
await browser.close();
