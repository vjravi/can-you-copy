import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { after, before, test } from 'node:test';
import { setup, wav } from './helpers.js';

const XSS = '<img src=x onerror=alert(1)>';
// Against a real app (CYC_URL) the data is kept, so names must not repeat.
const TAG = Math.random().toString(36).slice(2, 6);
let t;
let page;

before(async () => {
  t = await setup();
  page = t.page;
});
after(async () => t?.close());

const noOverflow = async (where) => {
  const [scroll, width] = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
  assert.ok(scroll <= width, `horizontal overflow on ${where}: ${scroll} > ${width}`);
};
const noInjected = async () => assert.equal(await page.locator('img').count(), 0, 'markup from data was parsed');
const see = (selector) => page.locator(selector).first().waitFor();

async function character(name) {
  await see('#char-name, #char-new');
  if (await page.locator('#char-name').count() === 0) await page.click('#char-new');
  await page.fill('#char-name', name);
  await page.click('#char-save');
  await page.locator('.chip[aria-pressed=true]', { hasText: name }).waitFor();
}

async function takeRecording() {
  await page.click('#rec');
  await see('#rec.on');
  await page.waitForTimeout(1200);
  await page.click('#rec');
}

test('create a character, with a hostile name kept as text', async () => {
  await page.goto('/');
  await see('#char-name, #char-new');
  await character(`Me ${TAG}`);
  assert.equal(await page.locator('#consent').isChecked(), false, 'consent must not be pre-ticked');
  await character(`${XSS} ${TAG}`);
  await noInjected();
  await page.click('#char-rename');
  await page.fill('#char-name', `Narrator ${TAG}`);
  await page.click('#char-save');
  await see('.chip:has-text("Narrator")');
  await page.click('#char-delete');
  await page.click('#confirm-yes');
  await page.locator('.chip', { hasText: 'Narrator' }).waitFor({ state: 'detached' });
  await page.locator('.chip', { hasText: `Me ${TAG}` }).click();
});

test('record takes with the fake microphone, play, redo and edit the text', async () => {
  await page.selectOption('#language', 'en');
  await see('#rec');
  assert.equal(await page.locator('#to-models').isDisabled(), true);
  await takeRecording();
  await page.locator('#hint', { hasText: '1 of 5' }).waitFor();
  await page.click('#sentence-0');
  await see('#play-take');
  const peaks = await page.evaluate(async () => {
    const characters = await (await fetch('/api/characters')).json();
    const me = characters.at(-1);
    const sets = await (await fetch(`/api/sets?character_id=${me.id}`)).json();
    const set = await (await fetch(`/api/sets/${sets[0].id}`)).json();
    const bytes = new Uint8Array(await (await fetch(set.clips[0].audio_url)).arrayBuffer());
    const view = new DataView(bytes.buffer);
    let top = 0;
    for (let i = 44; i + 1 < bytes.length; i += 2) top = Math.max(top, Math.abs(view.getInt16(i, true)));
    return { head: String.fromCharCode(...bytes.slice(0, 4)), top, seconds: set.clips[0].duration_s };
  });
  assert.equal(peaks.head, 'RIFF');
  assert.ok(peaks.top > 1000, `recording is silent: ${peaks.top}`);
  assert.ok(peaks.seconds >= 1.15 && peaks.seconds < 3, `odd length ${peaks.seconds}`);
  await page.click('#play-take');
  await see('#play-take:has-text("Stop")');
  await takeRecording();
  await page.locator('#hint', { hasText: '1 of 5' }).waitFor();
  await page.click('#sentence-1');
  await page.click('#edit-text');
  await page.fill('#said', `Something else ${XSS} entirely today`);
  await page.click('#save-text');
  await see('.say:has-text("Something else")');
  await takeRecording();
  await page.locator('#hint', { hasText: '2 of 5' }).waitFor();
  await noInjected();
  await t.shot('record-1280');
});

test('sentences stay during a recording, and new ones can be asked for', async () => {
  const shown = () => page.locator('.list li').allTextContents();
  const before = await shown();
  await page.reload();
  await see('#sentence-0');
  assert.deepEqual(await shown(), before);
  await page.click('#new-sentences');
  await page.locator('#hint', { hasText: '0 of 5' }).waitFor();
  const after = await shown();
  assert.equal(after.length, 5);
  assert.equal(after.filter((x) => before.includes(x)).length, 0);
  await see('#reuse'); // the earlier recordings are kept
  await takeRecording();
  await page.locator('#hint', { hasText: '1 of 5' }).waitFor();
});

test('blocked and missing microphones are explained', async () => {
  const other = await t.context.newPage();
  await other.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('no', 'NotAllowedError'); };
  });
  await other.goto('/#/new');
  await other.click('#rec');
  await other.locator('[role=alert]', { hasText: 'microphone is blocked' }).waitFor();
  await other.close();
});

test('upload files in German with a transcript', async () => {
  await page.click('#consent');
  await page.click('#seg-tab-upload');
  await page.selectOption('#language', 'de');
  const clip = (name, seconds) => ({ name, mimeType: 'audio/wav', buffer: wav(seconds) });
  await page.setInputFiles('#files', [clip('satz-2.wav', 4), clip('satz-1.wav', 5), clip('extra.wav', 3)]);
  await page.fill('#transcript', 'Die Geschwindigkeitsbegrenzung auf der Straße gilt erst ab morgen früh.\nÜber Öl und Äpfel spricht man in München gern.');
  await page.locator('#hint', { hasText: '3 files and 2 transcript lines' }).waitFor();
  assert.equal(await page.locator('#to-models').isDisabled(), true);
  await page.click('#remove-0');
  await page.click('#down-0');
  await page.setInputFiles('#textfile', {
    name: 'lines.txt', mimeType: 'text/plain',
    buffer: Buffer.from('\uFEFFDie Geschwindigkeitsbegrenzung auf der Straße gilt erst ab morgen früh.\r\nÜber Öl und Äpfel spricht man in München gern.\r\n'),
  });
  await page.locator('#hint', { hasText: 'match' }).waitFor();
  await t.shot('upload-1280');
  await page.click('#to-models');
  await see('#start');
});

const mockOnly = { skip: !!process.env.CYC_URL && 'needs the mock server' };

test('the model page lists both kinds, with cloning models chosen', async () => {
  await see('.mod');
  await t.shot('models-1280');
  await noInjected();
  // A light default may preselect only one voice, and the rating test compares several.
  const voices = page.locator('[aria-label="Voice cloning"] > div > .mod > input:enabled');
  for (let i = 0; i < Math.min(2, await voices.count()); i += 1) await voices.nth(i).check();
  await page.locator('#total', { hasText: 'free on disk' }).waitFor();
});

// Refresh and add by name would reach Hugging Face in a real app.
test('refresh the model list, add by name, accept a license', mockOnly, async () => {
  await page.locator('#light-set', { hasText: 'expect a long wait' }).waitFor();
  const link = await page.locator('.mod .extra a', { hasText: 'Source' }).first().boundingBox();
  assert.ok(link.height >= 44 && link.width >= 44, `small link: ${link.width}x${link.height}`);
  await page.selectOption('#sort', 'likes');
  await page.click('#refresh');
  await see('#refresh-result');
  await page.locator('#stamp', { hasText: 'Last refreshed' }).waitFor();
  await noInjected();
  t.mock.db.failRefresh = true;
  await page.click('#refresh');
  await page.locator('[role=alert]', { hasText: 'current list is unchanged' }).waitFor();
  t.mock.db.failRefresh = false;
  t.errors.length = 0; // the refused request is expected
  await page.fill('#add-id', 'someone/new-model');
  await page.click('#add');
  await see('#add-result');
  await page.locator('#search').pressSequentially('restricted');
  assert.equal(await page.locator('.mod').count(), 1);
  await page.check('[id="model-lic/restricted-asr"]');
  assert.equal(await page.locator('#start').isDisabled(), true);
  await page.check('[id="accept-lic/restricted-asr"]');
  assert.equal(await page.locator('#start').isDisabled(), false);
  await page.fill('#search', '');
  assert.equal(await page.locator('[id="model-big/huge-asr"]').isDisabled(), true);
  assert.equal(await page.locator('[id="model-qwen/asr-noconf"]').isChecked(), false);
  await page.check('[id="model-qwen/asr-noconf"]');
  await t.shot('models-1280');
});

test('run, reload resumes, then results', async () => {
  await page.click('#start');
  await see('[role=progressbar]');
  if (t.mock) await see('.job.running .state .spin'); // fake models can finish before a row shows as running
  await t.shot('run-1280');
  await page.reload();
  await see('[role=progressbar], #to-results');
  if (t.mock) {
    await see('#finishing .spin');
    await t.shot('finishing-1280');
  }
  await see('#to-results');
  await t.shot('finished-1280');
  await page.locator('#to-results').click({ timeout: 60000 });
  await see('#words .w');
});

test('results: words, scores, timing, detail, playback, transcripts, exports', async () => {
  await see('#detail');
  await see('#words .wave svg rect');
  await page.locator('#words .w').first().click();
  await page.locator('#detail', { hasText: 'Heard correctly by' }).waitFor();
  await page.locator('#words .w').nth(1).focus();
  await page.keyboard.press('Enter');
  assert.equal(await page.locator('#words .w').nth(1).getAttribute('aria-pressed'), 'true');
  await page.click('#seg-show-all');
  await see('#words .w .num');
  await page.click('#seg-show-low');
  await page.click('#seg-timing-native');
  if (t.mock) {
    await see('#words .flow');
    // The model knows where its last word starts but not where it ends.
    await page.locator('#words .ws:not(.wave)').first().locator('.w').last().click();
    await page.locator('#detail', { hasText: 'end not available' }).waitFor();
    await see('#words .band');
  }
  await page.click('#seg-timing-aligned');
  await page.locator('#threshold').fill('95');
  await see('#words .w.low');
  await page.locator('#threshold').fill('60');
  await page.click('#play');
  await see('#play:has-text("Stop")');
  await page.waitForFunction(() => parseFloat(document.querySelector('.ph').style.left) > 0);
  await page.click('#play');
  await page.locator('#transcripts', { hasText: 'straße' }).waitFor();
  await page.click('#seg-norm-raw');
  await page.locator('#transcripts', { hasText: 'Straße' }).waitFor();
  await page.click('#seg-norm-norm');
  await page.locator('#per-clip summary').click();
  await page.locator('#metadata summary').click();
  await page.locator('#metadata pre', { hasText: 'logprob' }).waitFor();
  await page.locator('#metadata summary').click();
  await page.locator('#per-clip summary').click();
  for (const kind of ['json', 'pdf']) {
    const href = await page.getAttribute(`#export-${kind}`, 'href');
    assert.match(href, new RegExp(`^/api/runs/[^/]+/export\\.${kind}$`));
    const download = page.waitForEvent('download');
    await page.click(`#export-${kind}`);
    const saved = await readFile(await (await download).path());
    assert.ok(saved.length > 0);
  }
  await noInjected();
  await t.shot('results-1280');
  await page.setViewportSize({ width: 720, height: 900 });
  await noOverflow('results 720');
  await t.shot('results-720');
  await page.setViewportSize({ width: 390, height: 844 });
  await noOverflow('results 390');
  await t.shot('results-390');
  await page.setViewportSize({ width: 360, height: 800 });
  await noOverflow('results 360');
  await page.setViewportSize({ width: 1280, height: 900 });
});

test('the highlight slider can be dragged with the mouse', async () => {
  const slider = page.locator('#threshold');
  await slider.scrollIntoViewIfNeeded();
  const box = await slider.boundingBox();
  const element = await slider.elementHandle();
  const y = box.y + box.height / 2;
  const drag = async (fraction) => page.mouse.move(box.x + box.width * fraction, y, { steps: 5 });
  await drag(0.6);
  await page.mouse.down();
  await drag(1);
  assert.equal(await slider.inputValue(), '95');
  assert.equal(await page.locator('#words output').innerText(), '95%');
  assert.ok(await page.locator('#words .w.low').count() > 0);
  await drag(0);
  assert.equal(await slider.inputValue(), '0');
  assert.equal(await page.locator('#words .w.low').count(), 0);
  await drag(0.62);
  await page.mouse.up();
  assert.ok(await element.evaluate((e) => e.isConnected), 'the slider was replaced while dragging');
});

test('blind rating, then reveal', async () => {
  assert.equal(await page.locator('#tab-asr[aria-current=page]').count(), 1);
  await page.click('#tab-tts');
  await see('#tab-tts[aria-current=page]');
  assert.equal(await page.locator('#menu-results[aria-current=page]').count(), 1);
  await see('.voice');
  const voices = await page.locator('.voice').count();
  assert.ok(voices >= 1);
  const before = await page.locator('main').innerText();
  assert.ok(!/Qwen TTS|Vox|Chatterbox|Qwen3-TTS|Ming/.test(before), 'model names shown before reveal');
  assert.equal(await page.locator('#reveal').isDisabled(), true);
  await see('.cwave svg');
  await page.click('#play-real');
  const said = await page.locator('#clone-text').innerText();
  assert.ok(!said.includes('Straße gilt'), 'the clones repeat a recorded sentence');
  for (let i = 0; i < voices; i += 1) {
    const voice = page.locator('.voice').nth(i);
    for (let q = 0; q < 3; q += 1) await voice.locator('.q').nth(q).locator('button').nth(Math.max(0, 3 - i)).click();
    await voice.locator('textarea').fill(`Note ${XSS}`);
    await voice.locator('textarea').blur();
  }
  await page.locator('#progress', { hasText: `${voices} of ${voices}` }).waitFor();
  await t.shot('clones-1280');
  const saved = page.waitForEvent('download');
  await page.locator('.voice a', { hasText: 'Download' }).first().click();
  assert.ok((await readFile(await (await saved).path())).length > 44);
  await page.click('#reveal');
  await see('#clone-table');
  assert.equal(await page.locator('.voice .dots button').first().isDisabled(), true);
  await noInjected();
  await t.shot('revealed-1280');
  await page.setViewportSize({ width: 390, height: 844 });
  await noOverflow('clones 390');
  await t.shot('clones-390');
  await page.setViewportSize({ width: 1280, height: 900 });
});

test('history: a second character, comparison, delete', async () => {
  await page.click('#menu-new');
  await character(`Actor ${TAG}`);
  await page.selectOption('#language', 'de');
  await page.click('#seg-tab-upload');
  await page.setInputFiles('#files', [{ name: 'a.wav', mimeType: 'audio/wav', buffer: wav(4) }]);
  await page.fill('#transcript', 'Ich möchte das lieber einmal aufnehmen als zweimal erklären.');
  await page.click('#to-models');
  await see('#start');
  // No consent for this character: cloning is off but recognition still runs.
  assert.equal(await page.locator('[aria-label="Voice cloning"] .mod > input').first().isDisabled(), true);
  await page.click('#start');
  await page.locator('#to-results').click({ timeout: 60000 });
  await see('#words .w');
  await page.click('#menu-history');
  await see('#compare table');
  const header = await page.locator('#compare thead').innerText();
  assert.ok(header.includes(`Me ${TAG}`) && header.includes(`Actor ${TAG}`), header);
  await page.locator('#compare', { hasText: '1 run' }).waitFor();
  await t.shot('history-1280');
  await page.setViewportSize({ width: 390, height: 844 });
  await noOverflow('history 390');
  await t.shot('history-390');
  await page.setViewportSize({ width: 1280, height: 900 });
  const count = await page.locator('.past').count();
  await page.locator('.past button').first().click();
  await page.click('#confirm-yes');
  await page.waitForFunction((n) => document.querySelectorAll('.past').length === n - 1, count);
});

test('earlier recordings can be reused', async () => {
  await page.click('#menu-new');
  await page.locator('.chip', { hasText: `Me ${TAG}` }).click();
  await page.selectOption('#language', 'de');
  await see('#reuse');
  const value = await page.locator('#reuse option').nth(1).getAttribute('value');
  await page.selectOption('#reuse', value);
  await see('#fresh');
  await page.locator('#hint', { hasText: 'earlier' }).waitFor();
  assert.equal(await page.locator('#rec').count(), 0);
});

test('narrow screens do not overflow', async () => {
  for (const width of [360, 390, 720]) {
    await page.setViewportSize({ width, height: 844 });
    for (const route of ['#/new', '#/history']) {
      await page.goto(`/${route}`);
      await see(route === '#/new' ? '#to-models' : '#runs');
      await noOverflow(`${route} ${width}`);
    }
    await page.goto('/#/new');
    await see('#to-models');
    await t.shot(`record-${width}`);
    if (await page.locator('#fresh').count() === 0) {
      await page.selectOption('#reuse', await page.locator('#reuse option').nth(1).getAttribute('value'));
    }
    await page.click('#to-models');
    await see('#start');
    await noOverflow(`models ${width}`);
    await t.shot(`models-${width}`);
  }
  await page.setViewportSize({ width: 1280, height: 900 });
});

test('reopening during a test returns to it, and it can be cancelled', mockOnly, async () => {
  await page.goto('/#/new');
  await see('#to-models');
  await page.selectOption('#language', 'de');
  await see('#reuse');
  await page.selectOption('#reuse', await page.locator('#reuse option').nth(1).getAttribute('value'));
  await see('#fresh');
  await page.click('#to-models');
  await page.click('#start');
  await see('#cancel');
  await page.goto('about:blank');
  await page.goto('/');
  await see('#cancel');
  assert.match(page.url(), /#\/run\//);
  await page.click('#cancel');
  await page.click('#confirm-yes');
  await page.locator('h1', { hasText: 'cancelled' }).waitFor();
  await t.shot('cancelled-1280');
});

test('a run that fails says why, and timing starts when the run does', mockOnly, async () => {
  await page.goto('/#/new');
  await see('#to-models');
  await page.selectOption('#reuse', await page.locator('#reuse option').nth(1).getAttribute('value'));
  await see('#fresh');
  await page.click('#to-models');
  await see('.mod');
  const checked = page.locator('.mod > input:checked');
  while (await checked.count()) await checked.first().click();
  await page.check('[id="model-lic/restricted-asr"]');
  await page.check('[id="accept-lic/restricted-asr"]');
  await page.click('#start');
  await page.locator('#elapsed', { hasText: 'Time' }).waitFor();
  await page.locator('#run-error', { hasText: 'No model finished' }).waitFor();
});

test('unknown addresses are handled', async () => {
  await page.goto('/#/results/doesnotexist');
  await page.locator('[role=alert]').waitFor();
  t.errors.splice(0, t.errors.length, ...t.errors.filter((e) => !/status of 404/.test(e)));
});

test('no console errors, dialogs or policy violations', () => {
  assert.deepEqual(t.errors, []);
});
