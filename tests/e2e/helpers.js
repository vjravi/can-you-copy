// Starts the mock API (or uses a running app at CYC_URL) and a browser with a fake microphone.
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright';
import { createMock } from './mock-server.js';

export function wav(seconds = 4, rate = 16000, pitch = 220) {
  const length = Math.round(seconds * rate);
  const b = Buffer.alloc(44 + length * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + length * 2, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(length * 2, 40);
  for (let i = 0; i < length; i += 1) {
    const envelope = Math.max(0.03, Math.abs(Math.sin(i / rate * 7) * Math.sin(i / rate * 2.3)));
    b.writeInt16LE(Math.round(12000 * envelope * Math.sin((2 * Math.PI * pitch * i) / rate)), 44 + i * 2);
  }
  return b;
}

export async function setup() {
  let url = process.env.CYC_URL;
  let mock = null;
  if (!url) {
    mock = createMock();
    await new Promise((done) => mock.server.listen(0, '127.0.0.1', done));
    url = `http://localhost:${mock.server.address().port}`;
  }
  const dir = await mkdtemp(join(tmpdir(), 'cyc-e2e-'));
  const mic = join(dir, 'mic.wav');
  await writeFile(mic, wav(10, 48000));
  const browser = await chromium.launch({
    executablePath: process.env.CYC_CHROME || undefined,
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${mic}`, '--autoplay-policy=no-user-gesture-required'],
  }).catch((error) => {
    mock?.server.close(); // An open server would keep the test process alive.
    throw error;
  });
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, permissions: ['microphone'], acceptDownloads: true, baseURL: url });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(`${m.text()} ${m.location().url}`));
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('dialog', (d) => {
    errors.push(`unexpected dialog: ${d.message()}`);
    d.dismiss();
  });
  const shots = process.env.CYC_SHOTS;
  if (shots) await mkdir(shots, { recursive: true });
  const shot = async (name) => {
    if (!shots) return;
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: join(shots, `${name}.png`), fullPage: true });
  };
  const close = async () => {
    await browser.close();
    mock?.server.closeAllConnections();
    mock?.server.close();
  };
  return { url, mock, browser, context, page, errors, shot, close, dir };
}
