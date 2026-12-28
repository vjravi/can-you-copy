// Record panel: one sentence at a time, saved to the server as soon as you stop.
import { api } from '../api.js';
import { h, swap, announce } from '../dom.js';
import { button, errorBox } from '../components.js';
import * as player from '../player.js';
import { startRecording, micProblem, MicError } from '../recorder.js';

const BARS = 44;
const MAX_SECONDS = 60;

/**
 * options: sentences, language, clips (Map position -> clip), locked (an earlier set, no new takes),
 * save(position, blob, transcript), retext(position, clip, text), onFresh(), onNew(), onProgress()
 */
export function recordPanel(options, ctx) {
  const root = h('div', { class: 'card recd' });
  const count = () => options.sentences.length;
  const firstOpen = () => Math.max(0, options.sentences.findIndex((_, i) => !options.clips.has(i)));
  let current = firstOpen();
  let recording = null;
  let pending = false; // waiting for the microphone or for the upload
  let editing = false;
  let problem = micProblem();
  let levels = [];
  let timer = 0;

  let gone = false;
  // Release the microphone when this panel is replaced or the page changes.
  const dispose = () => {
    gone = true;
    clearTimeout(timer);
    recording?.cancel();
    recording = null;
  };
  ctx.onCleanup(dispose);

  const bars = h('div', { class: 'live', 'aria-hidden': 'true' }, Array.from({ length: BARS }, () => h('i')));
  function paintLevels() {
    [...bars.children].forEach((bar, i) => {
      const level = levels[levels.length - BARS + i] || 0;
      bar.style.height = `${Math.max(5, Math.min(100, Math.sqrt(level) * 100))}%`;
    });
  }

  async function start() {
    player.stop();
    problem = null;
    editing = false;
    levels = [];
    pending = true;
    draw();
    try {
      const session = await startRecording((level) => {
        levels.push(level);
        paintLevels();
      });
      if (gone || !ctx.alive()) return session.cancel();
      recording = session;
      timer = setTimeout(finish, MAX_SECONDS * 1000);
      announce('Recording');
    } catch (error) {
      problem = error instanceof MicError ? error.message : 'The microphone could not be started.';
    }
    pending = false;
    draw();
  }

  async function finish() {
    if (!recording) return;
    clearTimeout(timer);
    const session = recording;
    const position = current;
    recording = null;
    pending = true;
    draw();
    const { blob, seconds } = await session.stop();
    if (gone || !ctx.alive()) return;
    if (seconds < 0.3) {
      pending = false;
      problem = 'That was too short. Press Record, read the sentence, then press Stop.';
      draw();
      return;
    }
    try {
      await options.save(position, blob, options.sentences[position]);
      announce('Sentence recorded');
      const next = options.sentences.findIndex((_, i) => !options.clips.has(i));
      if (next >= 0) current = next;
    } catch (error) {
      problem = error.message;
    }
    pending = false;
    if (ctx.alive()) {
      draw();
      options.onProgress();
    }
  }

  function go(index) {
    if (recording) return;
    player.stop();
    current = index;
    editing = false;
    draw();
  }

  function editor() {
    const clip = options.clips.get(current);
    const box = h('textarea', { id: 'said', rows: 3, lang: options.language, maxlength: 1000, value: options.sentences[current] });
    return h('div', { class: 'edit' },
      h('label', { for: 'said' }, 'What did you actually say?'), box,
      button('Save text', async () => {
        const text = box.value.trim();
        if (!text) return box.focus();
        try {
          await options.retext(current, clip, text);
          editing = false;
          problem = null;
        } catch (error) {
          problem = error.message;
        }
        draw();
        options.onProgress();
      }, { id: 'save-text' }));
  }

  function draw() {
    const clip = options.clips.get(current);
    const recorded = !!clip;
    const label = recording ? 'Stop' : pending ? 'One moment…' : recorded ? 'Record again' : 'Record';
    const hint = recording ? 'Recording. Press Stop when you have finished the sentence'
      : pending ? 'Getting ready'
        : options.locked ? 'Earlier recording. Start a new one to record again'
          : recorded ? 'Recorded' : 'Press Record, then read the sentence aloud';
    const play = recorded && !recording && button(clip.duration_s ? `Play take, ${clip.duration_s.toFixed(1)} s` : 'Play take',
      (e) => player.toggle(`${clip.audio_url}?v=${clip.stamp || 0}`, e.currentTarget), { id: 'play-take' });
    swap(root,
      h('div', { class: 'now' },
        h('span', { class: 'note' }, `Sentence ${current + 1} of ${count()}`),
        editing ? editor() : h('div', { class: 'say', lang: options.language }, options.sentences[current]),
        bars,
        h('div', { class: 'recbox' },
          problem && h('div', { class: 'alert', role: 'alert' }, h('p', null, problem)),
          !options.locked && h('button', {
            type: 'button', id: 'rec', class: `rec${recording ? ' on' : ''}`, disabled: pending,
            onclick: () => (recording ? finish() : start()),
          }, h('i', { 'aria-hidden': 'true' }), label),
          h('span', { class: 'note' }, hint),
          play,
          options.locked && button('Record something new', options.onFresh, { id: 'fresh' }),
          !editing && !recording && !pending && button('I said something different', () => {
            editing = true;
            draw();
            document.getElementById('said').focus();
          }, { id: 'edit-text', kind: 'txt' }))),
      h('div', { class: 'list' }, h('ul', null, options.sentences.map((text, i) => h('li', null, h('button', {
        type: 'button', id: `sentence-${i}`, 'aria-current': i === current && 'true', onclick: () => go(i),
      },
      h('span', { class: `ck${options.clips.has(i) ? ' y' : ''}` }, options.clips.has(i) && '✓'),
      h('span', { lang: options.language }, text, h('span', { class: 'sr' }, options.clips.has(i) ? ', recorded' : ', not recorded')))))),
        !options.locked && button('New sentences', options.onNew, { id: 'new-sentences', disabled: !!recording || pending })));
    paintLevels();
  }

  draw();
  return { node: root, dispose };
}
