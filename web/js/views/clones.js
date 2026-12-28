import { api } from '../api.js';
import { h, swap, announce } from '../dom.js';
import { button, empty, errorBox } from '../components.js';
import { fixed, NA } from '../format.js';
import { state, noteRun, isActive } from '../state.js';
import * as player from '../player.js';
import { waveform } from '../waveform.js';
import { tabs, exportLinks } from './results.js';

const SCORES = [['like_me', 'Sounds like me'], ['natural', 'Sounds natural'], ['overall', 'Overall']];
const rated = (c) => SCORES.every(([key]) => c.rating?.[key]);
const average = (c) => SCORES.reduce((sum, [key]) => sum + c.rating[key], 0) / SCORES.length;

export async function show(ctx) {
  const id = ctx.param === 'latest' ? state.latest?.id : ctx.param;
  const none = (text) => {
    ctx.setHero('Voice clones');
    swap(ctx.main, empty('No voice clones', text, h('a', { class: 'btn go', href: '#/new' }, 'Start a new test')));
  };
  if (!id) return none('Choose a voice cloning model in a test to rate clones here.');
  const run = await api.run(id);
  if (!ctx.alive()) return;
  noteRun(run);
  ctx.drawShell();
  if (isActive(run.status)) return location.replace(`#/run/${run.id}`);
  let data = await api.clones(run.id);
  if (!ctx.alive()) return;
  const failures = run.jobs.filter((j) => j.task === 'tts' && j.status !== 'done');
  if (!data.clones.length) {
    none(failures.map((j) => `${j.model.name}: ${j.message || j.status}`).join(' ') || 'This test did not make any clones.');
    return;
  }

  const top = h('div', { class: 'row sp' });
  const status = h('div');
  const outcome = h('div', { class: 'outcome' });
  const saving = new Map();
  const peaks = new Map();

  function heading() {
    if (!data.revealed) {
      ctx.setHero('Which one sounds like you?', 'Rate every voice first. The model names stay hidden until you finish.');
      return;
    }
    const ranked = data.clones.filter(rated).sort((a, b) => average(b) - average(a));
    const tie = ranked[1] && average(ranked[0]) === average(ranked[1]);
    ctx.setHero(data.clones.length === 1 ? 'Your voice clone' : tie ? 'You have a tie for first place' : ranked[0] ? `You preferred ${ranked[0].model.name || ranked[0].model}` : 'Your voice clones',
      'Your ratings, beside the measured scores.');
  }

  // Saves for one clone go out in order, so a slow one cannot overwrite a newer one.
  function save(clone) {
    const body = { like_me: null, natural: null, overall: null, notes: '', ...clone.rating };
    const next = (saving.get(clone.id) || Promise.resolve())
      .then(() => api.rate(clone.id, body))
      .then(() => status.replaceChildren(), (error) => swap(status, errorBox(`Rating not saved. ${error.message}`)));
    saving.set(clone.id, next);
    return next;
  }

  const nameOf = (clone) => (typeof clone.model === 'string' ? clone.model : clone.model?.name) || NA;

  function controls() {
    const done = data.clones.filter(rated).length;
    const reveal = button('Reveal the models', async () => {
      reveal.disabled = true;
      try {
        await Promise.all(saving.values());
        await api.reveal(run.id);
        data = await api.clones(run.id);
        heading();
        draw();
        announce('Model names revealed');
      } catch (error) {
        swap(status, errorBox(error.message));
        reveal.disabled = false;
      }
    }, { kind: 'go', id: 'reveal', disabled: done < data.clones.length });
    swap(top, tabs(run, 'tts'),
      h('div', { class: 'row' },
        !data.revealed && [h('span', { id: 'progress', role: 'status' }, `${done} of ${data.clones.length} rated`), reveal],
        exportLinks(run)));
  }

  function voice(clone) {
    const rating = (clone.rating ||= {});
    const wave = h('div', { class: 'cwave' });
    const paint = () => peaks.get(clone.id) && wave.replaceChildren(waveform(peaks.get(clone.id), `Waveform of ${clone.label}`));
    if (peaks.has(clone.id)) paint();
    else api.clonePeaks(clone.id, 80).then((p) => { peaks.set(clone.id, p.peaks); paint(); }, () => {});

    return h('article', { class: 'voice', 'data-clone': clone.id },
      h('div', { class: 'row sp' },
        h('div', null, h('h3', null, data.revealed ? nameOf(clone) : clone.label), data.revealed && h('span', { class: 'note' }, clone.label)),
        h('div', { class: 'row' },
          button('Play', (e) => player.toggle(clone.audio_url, e.currentTarget), { id: `play-${clone.id}`, 'aria-label': null }),
          h('a', { class: 'btn', id: `download-${clone.id}`, href: `/api/clones/${encodeURIComponent(clone.id)}/download`, download: '' }, 'Download'))),
      wave,
      h('div', null, SCORES.map(([key, text]) => {
        const dots = [1, 2, 3, 4, 5].map((v) => h('button', {
          type: 'button', id: `rate-${clone.id}-${key}-${v}`, 'aria-label': `${v}`, 'aria-pressed': String(rating[key] === v), disabled: data.revealed,
          onclick: () => {
            rating[key] = v;
            dots.forEach((dot, i) => dot.setAttribute('aria-pressed', String(i + 1 === v)));
            save(clone);
            controls();
          },
        }, h('i', null, v)));
        return h('div', { class: 'q' }, h('span', null, text), h('span', { class: 'dots', role: 'group', 'aria-label': `${clone.label}: ${text}, 1 to 5` }, dots));
      })),
      h('textarea', {
        id: `notes-${clone.id}`, rows: 2, maxlength: 2000, 'aria-label': `Notes on ${clone.label}`, placeholder: 'Notes', value: rating.notes || '', readonly: data.revealed,
        onchange: (e) => {
          rating.notes = e.target.value;
          save(clone);
        },
      }));
  }

  function results() {
    const headers = ['Model', 'Your average', 'Like me', 'Natural', 'Overall', 'Speaker similarity', 'Words misheard', 'Time per second of audio'];
    const ranked = [...data.clones].sort((a, b) => (rated(b) ? average(b) : 0) - (rated(a) ? average(a) : 0));
    return [
      h('table', { class: 'stack', id: 'clone-table' },
        h('thead', null, h('tr', null, headers.map((t) => h('th', { scope: 'col' }, t)))),
        h('tbody', null, ranked.map((c) => h('tr', null, [
          h('strong', null, nameOf(c)),
          rated(c) ? `${average(c).toFixed(1)} of 5` : NA,
          c.rating.like_me ?? NA, c.rating.natural ?? NA, c.rating.overall ?? NA,
          fixed(c.similarity), c.misheard ?? NA, fixed(c.realtime_factor, 2, ' s'),
        ].map((v, i) => h('td', { 'data-l': headers[i] }, v)))))),
      h('p', { class: 'note' }, `Similarity compares the voice with your ${run.clips.length > 1 ? 'last recording, which the models did not learn from' : 'recording'}. Higher is closer. Words misheard counts mistakes when a recognition model listens to the clone.`),
    ];
  }

  function draw() {
    controls();
    swap(outcome, data.revealed && results());
    swap(voices, data.clones.map(voice));
  }

  const voices = h('div', { class: 'voices' });
  const real = data.reference_audio_url && button('Play my recording', (e) => player.toggle(data.reference_audio_url, e.currentTarget), { id: 'play-real' });
  swap(ctx.main,
    h('section', null, top, status, outcome),
    h('section', null,
      h('p', { class: 'say-clone' }, 'Every clone says: ', h('span', { lang: run.language, id: 'clone-text' }, `“${data.text}”`)),
      real && h('div', { class: 'row' }, real, h('span', { class: 'note', lang: run.language }, `“${data.reference_text}”`)),
      h('p', { class: 'note' }, data.text !== data.reference_text
        ? `You have not recorded this sentence, so the models cannot copy how you said it. Compare the voice, not the words.${run.clips.length > 1 ? '' : ' With one clip, your recording is also what they learn from.'}`
        : run.clips.length > 1 ? 'Every clone says this same sentence. It is kept out of the audio they learn from.'
        : 'Every clone says this same sentence. With one clip it is also what they learn from. Add a second clip next time for a fairer comparison.'),
      voices,
      h('p', { class: 'note' }, '1 is poor and 5 is excellent.'),
      failures.length > 0 && h('ul', { class: 'failures' }, failures.map((j) => h('li', null, h('strong', null, j.model.name), ` did not finish. ${j.message || ''}`)))));
  heading();
  draw();
}
