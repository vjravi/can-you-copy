import { api } from '../api.js';
import { h, swap, announce } from '../dom.js';
import { button, confirmIn, errorBox } from '../components.js';
import { duration, plural } from '../format.js';
import { noteRun, isActive, languageName } from '../state.js';

function stageText(job) {
  if (job.status === 'done') return 'Done';
  if (job.status === 'failed') return 'Failed';
  if (job.status === 'cancelled') return 'Cancelled';
  if (job.status === 'queued') return 'Waiting';
  const names = { installing: 'Installing', downloading: 'Downloading', loading: 'Loading', running: job.task === 'tts' ? 'Cloning' : 'Transcribing' };
  return names[job.stage] || job.stage || 'Starting';
}

// What the app does after the last model, before the run is finished.
const AFTER = { aligning: 'Timing the words', comparing_voices: 'Comparing voices' };

const SPIN_MS = 900;

/** The page is redrawn every second, so the spinner picks up where the last one was. */
function spinner() {
  return h('i', { class: 'spin', 'aria-hidden': 'true', style: { animationDelay: `-${Date.now() % SPIN_MS}ms` } });
}

function jobRow(job) {
  const done = job.status === 'done';
  const running = job.status === 'running';
  // Loading a model gives no measure of how far it is, so only the spinner shows.
  const value = done ? 1 : running && job.stage !== 'loading' && typeof job.progress === 'number' ? Math.max(0, Math.min(1, job.progress)) : null;
  const percent = value === null ? (running ? null : 0) : Math.round(value * 100);
  return h('div', { class: `job ${job.status}`, id: `job-${job.id}` },
    h('span', null, h('strong', null, job.model.name), h('span', { class: 'sub' }, job.task === 'tts' ? 'Voice cloning' : 'Speech recognition')),
    h('div', {
      class: 'track', role: 'progressbar', 'aria-label': job.model.name,
      'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': percent,
    }, h('i', { style: { width: `${percent ?? 0}%` } })),
    h('span', { class: `state ${done ? 'good' : job.status === 'failed' ? 'bad' : 'note'}` }, running && spinner(), stageText(job),
      running && percent !== null && ` ${percent}%`),
    job.message && job.status !== 'done' && h('p', { class: `msg ${job.status === 'failed' ? 'bad' : 'note'}` }, job.message));
}

export async function show(ctx) {
  if (!ctx.param) {
    location.replace('#/new');
    return;
  }
  let run = await api.run(ctx.param);
  if (!ctx.alive()) return;

  const top = h('div', { class: 'row sp' });
  const holder = h('div');
  const warning = h('div');
  const jobs = h('div');
  const note = h('div');
  const tip = h('p', { class: 'note' }, 'The first run of a model sets up its software and downloads its weights, which can take a long time. Later runs skip this. You can close this page; the test keeps running.');
  swap(ctx.main, h('section', null,
    top, holder, warning, jobs, note,
    tip));

  let timer = 0;
  let said = '';
  let title = '';
  ctx.onCleanup(() => clearTimeout(timer));

  function draw() {
    const active = isActive(run.status);
    const finished = run.jobs.filter((j) => j.status === 'done').length;
    const failed = run.jobs.filter((j) => j.status === 'failed').length;
    const next = active ? 'Running your test'
      : run.status === 'done' ? 'Your results are ready'
        : run.status === 'cancelled' ? 'This test was cancelled' : 'This test failed';
    if (next !== title) {
      title = next;
      ctx.setHero(title, active ? 'Models run one at a time, so the speed comparison is fair.'
        : run.status === 'done' ? `${plural(finished, 'model')} finished${failed ? `, ${failed} failed` : ''}.` : null);
    }
    noteRun(run);
    ctx.drawShell();

    const end = run.finished_at ? Date.parse(run.finished_at) : Date.now();
    const elapsed = run.started_at
      ? `Time ${active ? 'so far' : 'taken'}: ${duration((end - Date.parse(run.started_at)) / 1000)}`
      : active ? 'Waiting to start' : 'Did not start';
    const hasAsr = run.jobs.some((j) => j.task === 'asr');
    // A cancelled run can still hold finished models worth reading.
    const open = finished > 0 && !active;
    swap(top,
      h('div', null,
        h('h2', null, `${finished} of ${run.jobs.length} complete`),
        h('p', { class: 'note' }, `${run.character.name}, ${languageName(run.language)}. `, h('span', { id: 'elapsed' }, elapsed))),
      h('div', { class: 'row' },
        active && button('Cancel test', () => confirmIn(holder, 'Cancel this test? Finished models keep their results.', 'Cancel test', async () => {
          run = await api.cancelRun(run.id) ?? run;
          clearTimeout(timer);
          poll();
        }), { id: 'cancel' })));
    swap(jobs, run.jobs.map(jobRow));

    const current = run.jobs.find((j) => j.status === 'running');
    // All models are finished, but the run is not: timings and voice checks are still to come.
    const wrapping = active && run.jobs.every((j) => !['queued', 'running'].includes(j.status));
    tip.hidden = !active || wrapping;
    const after = wrapping ? AFTER[run.stage] || 'Finishing up' : null;
    swap(note,
      after && h('div', { class: 'wrapup', id: 'finishing' }, spinner(),
        h('span', null, h('strong', null, `${after}…`), h('span', { class: 'sub' }, 'Almost done. A button to your results will appear here.'))),
      open && h('div', { class: 'wrapup' }, h('strong', null, title),
        h('a', { class: 'btn go', id: 'to-results', href: hasAsr ? `#/results/${run.id}` : `#/clones/${run.id}` }, 'View results')),
      !active && !open && h('div', { class: 'wrapup' }, h('a', { class: 'btn go', href: '#/new' }, 'Start a new test')),
      run.error && h('div', { class: 'alert', role: 'alert', id: 'run-error' }, h('p', null, run.error)));
    const status = active ? after || (current ? `${current.model.name}: ${stageText(current)}` : 'Waiting to start') : title;
    if (status !== said) {
      said = status;
      announce(status);
    }
  }

  async function poll() {
    clearTimeout(timer);
    try {
      run = await api.run(run.id);
      if (!ctx.alive()) return;
      warning.replaceChildren();
      draw();
    } catch (error) {
      if (!ctx.alive()) return;
      swap(warning, errorBox(`${error.message} Trying again.`));
    }
    if (isActive(run.status)) timer = setTimeout(poll, 1000);
  }

  draw();
  if (isActive(run.status)) timer = setTimeout(poll, 1000);
}
