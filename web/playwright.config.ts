import { resolve } from 'node:path';
import { defineConfig, devices } from '@playwright/test';

// End-to-end tests run the real server (python -m cwar serve) on a data root produced by
// `python -m cwar demo --fast` and the built web app (npm run build). Run from web/.
const python = process.env.CWAR_PYTHON
  ?? (process.platform === 'win32' ? resolve('..', '.venv', 'Scripts', 'python.exe') : resolve('..', '.venv', 'bin', 'python'));
const data = process.env.CWAR_DATA ?? resolve('..', 'data');
const port = Number(process.env.CWAR_E2E_PORT ?? 8765);

export default defineConfig({
  testDir: 'e2e',
  timeout: 120_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    viewport: { width: 1280, height: 800 },
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: { args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] },
      },
    },
  ],
  webServer: {
    command: `"${python}" -m cwar serve --data "${data}" --port ${port} --web dist --host 127.0.0.1`,
    url: `http://127.0.0.1:${port}/api/health`,
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
