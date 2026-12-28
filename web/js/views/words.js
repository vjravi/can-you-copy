// Word by word: real waveform, one lane per model, a detail panel for the chosen word.
import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button, segmented } from '../components.js';
import { fixed, pct, plural, NA } from '../format.js';
import * as player from '../player.js';
import { waveform } from '../waveform.js';
import { sequence, timeOf, timed, scale, place, textWidth } from './timeline.js';

const CONFIDENCE = {
  word: ['Word confidence', 'The model reports a score for each word.'],
  derived: ['Derived from token logprobs', 'Calculated as exp(mean token logprob).'],
  none: ['Not exposed by this model', 'This model gives no usable score, so words stay gray.'],
  todo: ['Not supported by our adapter yet', 'The model may expose scores, but our adapter does not read them yet.'],
};
const HEAD = 212;

/** ui keeps the choices: clipId, show, timing, threshold, pick. */
export function wordView(run, jobs, ui, ctx, onClip) {
  const root = h('section', { id: 'words' });
  const peaks = new Map();
  const clipResult = (job, clipId) => job.result.clips.find((c) => c.clip_id === clipId);
  const anyAligned = jobs.some((j) => j.result.clips.some((c) => (c.words || []).some((w) => timeOf(w, 'aligned'))));
  if (!anyAligned) ui.timing = 'native';
  const percent = (word) => (typeof word.confidence === 'number' ? Math.round(word.confidence * 100) : null);

  function agreement(clipId, refIndex) {
    return jobs.filter((job) => {
      const clip = clipResult(job, clipId);
      return clip && sequence(clip).some((i) => i.refIndex === refIndex && i.word?.op === 'ok');
    }).length;
  }

  function wordButton(job, item, style) {
    const picked = ui.pick && ui.pick.job === job.id && ui.pick.key === keyOf(item);
    const base = {
      type: 'button', id: `w-${job.id}-${keyOf(item)}`, style, 'aria-pressed': String(!!picked),
      onclick: () => {
        ui.pick = { job: job.id, key: keyOf(item) };
        draw();
      },
    };
    if (item.missed) {
      return h('button', { ...base, class: `w miss${picked ? ' pick' : ''}`, title: 'Missed word', 'aria-label': `${item.text}, missed word` },
        h('span', null, item.text));
    }
    const pc = percent(item.word);
    const wrong = item.word.op !== 'ok';
    const low = pc !== null && pc < ui.threshold;
    const score = pc === null ? 'no confidence score' : `${pc}% confidence`;
    return h('button', {
      ...base, class: `w${wrong ? ' err' : ''}${low ? ' low' : ''}${picked ? ' pick' : ''}`,
      'data-score': pc, title: score, 'aria-label': `${item.text}, ${score}${wrong ? ', error' : ''}`,
    },
    h('span', { class: ui.show === 'all' && pc !== null ? 'num' : null }, ui.show === 'all' && pc !== null ? `${pc}%` : item.text),
    h('em', { class: pc === null ? 'none' : null }, pc !== null && h('i', { style: { width: `${pc}%` } })));
  }

  const keyOf = (item) => (item.missed ? `m${item.refIndex}` : `w${item.index}`);
  const label = (item) => textWidth(item.text || ' ', !item.missed && item.word.op !== 'ok');

  function laneHead(job, clip) {
    const errors = clip ? clip.errors.sub + clip.errors.del + clip.errors.ins : null;
    const scores = clip?.words.some((w) => typeof w.confidence === 'number');
    return h('div', { class: 'lh' },
      h('strong', null, job.model.name),
      h('small', { class: errors ? 'bad' : '' }, errors === null ? 'No result' : errors ? plural(errors, 'error') : 'No errors'),
      clip && !scores && h('small', null, ' · no scores'));
  }

  function lane(job, clip, items, pps) {
    if (!clip) return h('div', { class: 'lane' }, laneHead(job, clip), h('span', { class: 'note' }, 'This model returned nothing for this sentence.'));
    let body;
    if (!items.length) body = h('span', { class: 'note' }, 'This model heard no words.');
    else if (timed(items, ui.timing)) {
      const boxes = place(items, ui.timing, pps, label);
      body = h('div', { class: 'ws', lang: clip.language || run.language }, boxes.map((b) => wordButton(job, b.item, { left: `${b.left}px`, width: `${b.width}px` })));
    } else {
      body = h('div', null,
        h('div', { class: 'flow', lang: clip.language || run.language }, items.map((i) => wordButton(job, i))),
        h('p', { class: 'note small' }, ui.timing === 'aligned' ? 'No shared aligner timings for this sentence, so words are listed in order.'
          : 'This model has no word timings of its own, so words are listed in order.'));
    }
    return h('div', { class: 'lane', 'data-job': job.id }, laneHead(job, clip), body);
  }

  function detail(clipId, lanes) {
    const found = ui.pick && lanes.find((l) => l.job.id === ui.pick.job);
    const item = found && found.items.find((i) => keyOf(i) === ui.pick.key);
    if (!item) return h('div', { class: 'det' }, h('p', { class: 'note wide' }, 'Select a word to see its score, timing and tokens.'));
    const { job } = found;
    const [name, how] = CONFIDENCE[job.model.confidence] || [NA, ''];
    const heard = item.refIndex === null ? NA : `${agreement(clipId, item.refIndex)} of ${jobs.length} models`;
    const word = item.word;
    const verdict = item.missed ? 'You said this, but the model left it out'
      : word.op === 'ok' ? 'Matches what you said' : word.op === 'sub' ? `You said “${word.ref ?? NA}”` : 'Extra word';
    const span = (t) => (!t ? NA : typeof t.end === 'number' ? `${t.start.toFixed(2)} to ${t.end.toFixed(2)} s` : `From ${t.start.toFixed(2)} s, end not available`);
    const entry = (term, value, cls) => h('div', { class: cls }, h('dt', null, term), h('dd', null, value));
    return h('div', { class: 'det', 'aria-live': 'polite', id: 'detail' },
      h('div', null, h('div', { class: 'big', lang: run.language }, item.text),
        h('p', { class: !item.missed && word.op === 'ok' ? 'note' : 'bad' }, verdict)),
      h('dl', null,
        entry('Model', job.model.name),
        !item.missed && entry('Confidence', pct(word.confidence, 0)),
        !item.missed && entry('Time, shared aligner', span(timeOf(word, 'aligned'))),
        !item.missed && entry('Time, this model', span(timeOf(word, 'native'))),
        entry('Heard correctly by', heard),
        !item.missed && entry('Compared as', word.norm || NA),
        !item.missed && h('div', { class: 'wide' },
          h('dt', null, `${name}. ${how}`),
          h('dd', { class: 'tokens' }, word.tokens?.length
            ? word.tokens.map((t) => h('span', null, h('code', null, t.text), ` ${fixed(t.logprob, 3)}`))
            : 'Token details not available'))));
  }

  function draw() {
    const clipId = ui.clipId;
    const index = Math.max(0, run.clips.findIndex((c) => c.id === clipId));
    const clip = run.clips[index];
    const lanes = jobs.map((job) => {
      const result = clipResult(job, clipId);
      return { job, result, items: result ? sequence(result) : [] };
    });
    const data = peaks.get(clipId);
    const seconds = data?.duration_s || clip.duration_s || 1;
    const pps = scale(lanes.map((l) => l.items), ui.timing, seconds, label);
    const wavePx = Math.round(seconds * pps);
    const ends = lanes.flatMap((l) => (timed(l.items, ui.timing) ? place(l.items, ui.timing, pps, label).map((b) => b.left + b.width) : []));
    const trackPx = Math.ceil(Math.max(wavePx, ...ends, 0));

    const picked = ui.pick && lanes.find((l) => l.job.id === ui.pick.job)?.items.find((i) => keyOf(i) === ui.pick.key);
    const time = picked?.word && (timeOf(picked.word, ui.timing) || timeOf(picked.word, 'native'));
    const band = time && h('span', { class: 'band', style: { left: `${time.start * pps}px`, width: `${typeof time.end === 'number' ? (time.end - time.start) * pps : 2}px` } });
    const head = h('span', { class: 'ph' });
    const scroller = h('div', { class: 'scroll', tabindex: 0, role: 'region', 'aria-label': 'Waveform and words', 'data-keep-scroll': 'timeline' });
    const onTick = (at) => {
      head.style.opacity = at === null ? '0' : '1';
      if (at === null) return;
      const x = at * wavePx;
      head.style.left = `${x}px`;
      const visible = scroller.clientWidth - HEAD;
      if (x < scroller.scrollLeft || x > scroller.scrollLeft + visible - 30) scroller.scrollLeft = Math.max(0, x - 40);
    };
    const key = `clip:${clipId}`;
    const play = button('Play', (e) => player.toggle(api.clipAudio(clipId), e.currentTarget, onTick, key), { kind: 'go', id: 'play' });

    const sentence = h('select', {
      id: 'sentence',
      onchange: (e) => {
        player.stop();
        ui.clipId = e.target.value;
        ui.pick = null;
        scroller.scrollLeft = 0;
        draw();
        onClip();
      },
    }, run.clips.map((c, i) => h('option', { value: c.id }, `${i + 1} of ${run.clips.length}`)));
    sentence.value = clip.id;

    scroller.append(h('div', { class: 'tl', style: { 'min-width': `${trackPx + HEAD + 44}px` } },
      h('div', { class: 'lane' },
        h('div', { class: 'lh' }, h('strong', null, 'Your recording'), h('small', null, `${seconds.toFixed(1)} seconds`)),
        h('div', { class: 'ws wave', style: { width: `${wavePx}px` } },
          band,
          data ? waveform(data.peaks, `Waveform of sentence ${index + 1}`)
            : h('span', { class: 'note' }, data === null ? 'Waveform not available' : 'Loading waveform…'),
          head)),
      lanes.map((l) => lane(l.job, l.result, l.items, pps))));

    const slider = h('input', {
      type: 'range', id: 'threshold', min: 0, max: 95, step: 5, value: ui.threshold,
      // Update in place: redrawing would replace the slider while it is being dragged.
      oninput: (e) => {
        ui.threshold = Number(e.target.value);
        readout.textContent = `${ui.threshold}%`;
        for (const word of root.querySelectorAll('[data-score]')) word.classList.toggle('low', Number(word.dataset.score) < ui.threshold);
      },
    });
    const readout = h('output', null, `${ui.threshold}%`);

    const timing = segmented('timing', [['aligned', 'Shared aligner'], ['native', 'Each model']], ui.timing, (v) => {
      ui.timing = v;
      draw();
    }, 'Timing from');
    if (!anyAligned) timing.firstChild.disabled = true;

    swap(root,
      h('div', { class: 'row sp' }, h('h2', null, 'Word by word'), h('label', { class: 'f', for: 'sentence' }, 'Sentence', sentence)),
      !anyAligned && h('p', { class: 'note' }, 'Shared aligner timings are not available for this test, so each model’s own timings are used.'),
      h('div', { class: 'card' },
        h('div', { class: 'ctl' }, play,
          segmented('show', [['low', 'Words'], ['all', 'Confidence']], ui.show, (v) => {
            ui.show = v;
            draw();
          }, 'Show'),
          h('span', { class: 'row' }, 'Timing from ', timing),
          h('label', { class: 'f', for: 'threshold' }, 'Highlight below ', readout, slider)),
        scroller,
        detail(clipId, lanes)),
      h('div', { class: 'key' },
        h('span', null, h('i'), 'Longer line, more confident'),
        h('span', { class: 'bad' }, h('b', null, 'Word'), '\u00a0 Error'),
        h('span', null, h('span', { class: 'lowkey' }, 'Word'), '\u00a0 Below your highlight level'),
        h('span', null, h('del', null, 'Word'), '\u00a0 Missed')),
      h('p', { class: 'note' }, 'Compare confidence within one model only. Models use different scales.'));
    player.rebind(key, play, onTick);

    if (data === undefined) {
      peaks.set(clipId, null);
      api.clipPeaks(clipId, 500).then((p) => {
        peaks.set(clipId, p);
        if (ctx.alive()) draw();
      }, () => {});
    }
  }

  // Start with a mistake selected, if there is one, so the detail panel shows what it can do.
  if (!ui.pick) {
    for (const job of jobs) {
      const result = clipResult(job, ui.clipId);
      const item = result && sequence(result).find((i) => i.word?.op === 'sub');
      if (item) {
        ui.pick = { job: job.id, key: keyOf(item) };
        break;
      }
    }
  }
  draw();
  document.fonts.ready.then(() => ctx.alive() && draw());
  return root;
}
