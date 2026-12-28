import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { empty, segmented } from '../components.js';
import { pct, fixed, gb, plural, when, NA } from '../format.js';
import { state, noteRun, isActive, languageName } from '../state.js';
import { wordView } from './words.js';

const kept = new Map(); // run id -> the choices made on this page

/** The box around a run's results, with a tab on top for each kind of result it has. */
export function resultBox(run, active, ...content) {
  const asr = run.jobs.filter((j) => j.task === 'asr').length;
  const tab = (kind, page, title, text) => h('a', { id: `tab-${kind}`, href: `#/${page}/${run.id}`, 'aria-current': active === kind && 'page' },
    h('strong', null, title), h('span', { class: 'sub' }, text));
  return h('div', { class: 'results' },
    h('div', { class: 'tabrow' },
      h('nav', { class: 'tabs', 'aria-label': 'Result type' },
        asr > 0 && tab('asr', 'results', 'Speech recognition', plural(asr, 'model')),
        (run.clone_count > 0 || active === 'tts') && tab('tts', 'clones', 'Voice cloning', plural(run.clone_count, 'voice'))),
      h('div', { class: 'row' },
        h('a', { class: 'btn', id: 'export-json', href: api.exportUrl(run.id, 'json'), download: '' }, 'Export JSON'),
        h('a', { class: 'btn', id: 'export-pdf', href: api.exportUrl(run.id, 'pdf'), download: '' }, 'Export PDF'))),
    h('div', { class: 'panel' }, content));
}

const rank = (a, b) => (a.metrics.errors.total - b.metrics.errors.total) || ((a.metrics.cer ?? 9) - (b.metrics.cer ?? 9));

function headline(ctx, run, scored) {
  if (!scored.length) return ctx.setHero('No model finished', 'See the messages below, then try again.');
  const [best] = scored;
  const tie = scored.filter((j) => j.metrics.errors.total === best.metrics.errors.total).length;
  const n = best.metrics.errors.total;
  return ctx.setHero(
    tie > 1 ? `${tie} models tied for the fewest errors` : `${best.model.name} made the fewest errors`,
    `${plural(n, 'error')}${tie > 1 ? ' each' : ''} in ${plural(best.metrics.ref_words, 'word')} of ${languageName(run.language)}. This is a small sample, so treat close scores as a tie.`);
}

const table = (headers, rows) => h('table', { class: 'stack' },
  h('thead', null, h('tr', null, headers.map((t) => h('th', { scope: 'col' }, t)))),
  h('tbody', null, rows.map((cells) => h('tr', null, cells.map((cell, i) => h('td', { 'data-l': headers[i] }, cell))))));

function summary(run, scored) {
  const detect = run.language_mode === 'detect';
  const top = Math.max(0.01, ...scored.map((j) => j.metrics.wer_high ?? j.metrics.wer ?? 0));
  const at = (x) => `${Math.min(100, (x / top) * 100)}%`;
  const errorRate = ({ metrics: m }) => {
    const range = m.wer_low !== null && m.wer_high !== null && m.wer_low !== undefined;
    return h('span', { class: 'werb', title: range ? `Likely range ${pct(m.wer_low, 0)} to ${pct(m.wer_high, 0)}` : null },
      m.wer !== null && h('span', { class: 'rng', 'aria-hidden': 'true' },
        range && h('i', { style: { left: at(m.wer_low), width: at(m.wer_high - m.wer_low) } }),
        h('b', { style: { left: at(m.wer) } })),
      pct(m.wer),
      range && h('span', { class: 'sr' }, `, likely range ${pct(m.wer_low, 0)} to ${pct(m.wer_high, 0)}`));
  };
  const detected = (job) => {
    const codes = [...new Set(job.result.clips.map((c) => c.language).filter(Boolean))];
    const ok = job.metrics.language_correct;
    if (!codes.length) return NA;
    return h('span', { class: ok === false ? 'bad' : '' }, codes.map(languageName).join(', '));
  };
  const headers = ['Model', 'Word error rate', 'Errors', 'Character error rate', 'Time per second of audio', 'Peak memory', ...(detect ? ['Language heard'] : [])];
  return table(headers, scored.map((job) => {
    const m = job.metrics;
    return [
      h('strong', null, job.model.name),
      errorRate(job),
      h('span', null, m.errors.total, h('span', { class: 'sub' }, `${m.errors.sub} wrong, ${m.errors.del} missed, ${m.errors.ins} extra`)),
      pct(m.cer),
      fixed(m.realtime_factor, 2, ' s'),
      gb(m.peak_memory_gb),
      ...(detect ? [detected(job)] : []),
    ];
  }));
}

function modelDetails(scored) {
  return table(['Model', 'Device', 'Load time', 'Run time', 'Audio', 'Precision', 'Mean confidence', 'License'], scored.map((job) => [
    h('span', null, h('strong', null, job.model.name), h('span', { class: 'sub' }, job.model.id)),
    job.metrics.device || NA,
    fixed(job.metrics.load_s, 1, ' s'),
    fixed(job.metrics.inference_s, 1, ' s'),
    fixed(job.metrics.audio_s, 1, ' s'),
    job.metrics.precision || NA,
    pct(job.metrics.mean_confidence, 0),
    job.model.license || NA,
  ]));
}

// Display version of the compared form: lower case, no punctuation.
const plain = (text) => text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{M}\p{N}\s'’-]/gu, '').replace(/\s+/g, ' ').trim();

function transcripts(run, jobs, ui) {
  const root = h('section', { id: 'transcripts' });
  function draw() {
    const clip = run.clips.find((c) => c.id === ui.clipId) || run.clips[0];
    const words = ui.norm === 'norm';
    const line = (result) => {
      if (!result) return h('span', { class: 'note' }, 'No result');
      const missedAt = (at) => (result.missed || []).filter((m) => (m.after_word ?? -1) === at).map((m) => h('del', null, words ? plain(m.ref) : m.ref));
      const out = [...missedAt(-1)];
      result.words.forEach((w, i) => {
        const text = words ? w.norm : w.text.trim();
        const ref = words && w.ref ? plain(w.ref) : w.ref;
        if (w.op === 'ok') out.push(text);
        else if (w.op === 'ins') out.push(h('ins', null, text));
        else out.push(h('del', null, ref), ' ', h('ins', null, text));
        out.push(...missedAt(i));
      });
      if (!result.words.length) out.push(result.text || h('span', { class: 'note' }, 'Nothing heard'));
      return h('span', { lang: result.language || run.language }, out.flatMap((part) => [part, ' ']));
    };
    const rows = [['You said', h('span', { lang: run.language }, words ? plain(clip.transcript) : clip.transcript)],
      ...jobs.map((job) => [job.model.name, line(job.result.clips.find((c) => c.clip_id === clip.id))])];
    const perClip = table(['Model', 'Word error rate', 'Character error rate', 'Language', 'Run time', 'Raw text'], jobs.map((job) => {
      const r = job.result.clips.find((c) => c.clip_id === clip.id);
      return [h('strong', null, job.model.name), pct(r?.wer), pct(r?.cer), r?.language ? languageName(r.language) : NA,
        fixed(r?.inference_s, 2, ' s'), h('span', { lang: r?.language || run.language }, r?.text ?? NA)];
    }));
    swap(root,
      h('div', { class: 'row sp' }, h('h2', null, 'Transcripts'),
        segmented('norm', [['norm', 'Words only'], ['raw', 'As written']], ui.norm, (v) => {
          ui.norm = v;
          draw();
        }, 'Text form')),
      h('div', null, rows.map(([name, text]) => h('div', { class: 'diff' }, h('strong', null, name), text))),
      h('details', { id: 'per-clip', open: ui.open.clip, ontoggle: (e) => { ui.open.clip = e.target.open; } },
        h('summary', null, 'Numbers for this sentence'), perClip));
  }
  draw();
  return { root, draw };
}

export async function show(ctx) {
  const id = ctx.param === 'latest' ? state.latest?.id : ctx.param;
  if (!id) {
    ctx.setHero('Results');
    swap(ctx.main, empty('No results yet', 'Run a test to see results here.', h('a', { class: 'btn go', href: '#/new' }, 'Start a new test')));
    return;
  }
  const run = await api.run(id);
  if (!ctx.alive()) return;
  noteRun(run);
  ctx.drawShell();
  if (isActive(run.status)) return location.replace(`#/run/${run.id}`);
  const all = run.jobs.filter((j) => j.task === 'asr');
  if (!all.length) return location.replace(`#/clones/${run.id}`);

  const scored = all.filter((j) => j.status === 'done' && j.result && j.metrics).sort(rank);
  const failed = all.filter((j) => !scored.includes(j));
  headline(ctx, run, scored);

  const meta = h('p', { class: 'note' }, `${run.character.name}, ${languageName(run.language)}, ${when(run.created_at)}. `,
    run.language_mode === 'detect' ? 'Models detected the language.' : 'Models were told the language.');
  const problems = failed.length > 0 && h('ul', { class: 'failures' }, failed.map((j) =>
    h('li', null, h('strong', null, j.model.name), ` ${j.status === 'cancelled' ? 'was cancelled' : 'failed'}. `, j.message || '')));

  const runError = run.error && h('div', { class: 'alert', role: 'alert', id: 'run-error' }, h('p', null, run.error));
  if (!scored.length) {
    swap(ctx.main, resultBox(run, 'asr', h('section', null, meta, runError, problems)));
    return;
  }

  const hasError = (clip) => scored.some((j) => j.result.clips.some((c) => c.clip_id === clip.id && c.errors.sub + c.errors.del + c.errors.ins > 0));
  const ui = kept.get(run.id) || {
    clipId: (run.clips.find(hasError) || run.clips[0]).id,
    show: 'low', timing: 'aligned', threshold: 60, pick: null, norm: 'norm', open: {},
  };
  kept.set(run.id, ui);

  const text = transcripts(run, scored, ui);
  const raw = () => JSON.stringify({ run: run.id, language: run.language, language_mode: run.language_mode, models: all }, null, 2);
  const pre = h('pre', { tabindex: 0 });
  const everything = h('details', { id: 'metadata', ontoggle: (e) => { if (e.target.open && !pre.textContent) pre.textContent = raw(); } },
    h('summary', null, 'All metadata'), pre);

  swap(ctx.main, resultBox(run, 'asr',
    h('section', null, meta, runError, summary(run, scored),
      h('p', { class: 'note rn' }, 'The pale line beside each error rate shows its likely range.'),
      h('p', { class: 'note' }, 'A number written differently, such as “9” for “nine”, counts as an error.'),
      run.clips.length < 5 && h('p', { class: 'note' }, 'Fewer than five sentences gives a very wide range.'),
      problems),
    wordView(run, scored, ui, ctx, text.draw),
    text.root,
    h('section', null, h('h2', null, 'Models in detail'), modelDetails(scored),
      h('p', { class: 'note' }, 'Mean confidence is for reading one model. It does not rank models against each other.'),
      everything)));
}
