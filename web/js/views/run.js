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
  const names = { downloading: 'Downloading', loading: 'Loading', running: job.task === 'tts' ? 'Cloning' : 'Transcribing' };
  return names[job.stage] || job.stage || 'Starting';
}

function jobRow(job) {
  const done = job.status === 'done';
  const running = job.status === 'running';
  const value = done ? 1 : running && typeof job.progress === 'number' ? Math.max(0, Math.min(1, job.progress)) : null;
  const percent = value === null ? (running ? null : 0) : Math.round(value * 100);
  return h('div', { class: `job ${job.status}`, id: `job-${job.id}` },
    h('span', null, h('strong', null, job.model.name), h('span', { class: 'sub' }, job.task === 'tts' ? 'Voice cloning' : 'Speech recognition')),
    h('div', {
      class: `track${running && value === null ? ' busy' : ''}`, role: 'progressbar', 'aria-label': job.model.name,
      'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': percent,
    }, h('i', { style: { width: `${percent ?? 35}%` } })),
    h('span', { class: `state ${done ? 'good' : job.status === 'failed' ? 'bad' : 'note'}` }, stageText(job),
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
  swap(ctx.main, h('section', null,
    top, holder, warning, jobs, note,
    h('p', { class: 'note' }, 'The first run of a model sets up its software and downloads its weights, which can take a long time. Later runs skip this. You can close this page; the test keeps running.')));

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
        : run.error || (run.status === 'done' ? `${plural(finished, 'model')} finished${failed ? `, ${failed} failed` : ''}.` : null));
    }
    noteRun(run);
    ctx.drawShell();

    const end = run.finished_at ? Date.parse(run.finished_at) : Date.now();
    const elapsed = duration((end - Date.parse(run.started_at || run.created_at)) / 1000);
    const hasAsr = run.jobs.some((j) => j.task === 'asr');
    // A cancelled run can still hold finished models worth reading.
    const open = finished > 0 && !active;
    swap(top,
      h('div', null,
        h('h2', null, `${finished} of ${run.jobs.length} complete`),
        h('p', { class: 'note' }, `${run.character.name}, ${languageName(run.language)}. `, h('span', { id: 'elapsed' }, `Time ${active ? 'so far' : 'taken'}: ${elapsed}`))),
      h('div', { class: 'row' },
        active && button('Cancel test', () => confirmIn(holder, 'Cancel this test? Finished models keep their results.', 'Cancel test', async () => {
          run = await api.cancelRun(run.id) ?? run;
          clearTimeout(timer);
          poll();
        }), { id: 'cancel' }),
        open && h('a', { class: 'btn go', id: 'to-results', href: hasAsr ? `#/results/${run.id}` : `#/clones/${run.id}` }, 'View results'),
        !active && !open && h('a', { class: 'btn go', href: '#/new' }, 'Start a new test')));
    swap(jobs, run.jobs.map(jobRow));

    const current = run.jobs.find((j) => j.status === 'running');
    // After the last model, the run stays open while the shared aligner times the words.
    const finishing = active && run.jobs.every((j) => j.status !== 'queued' && j.status !== 'running');
    swap(note, finishing && h('p', { class: 'note', id: 'finishing' }, 'All models are done. Finishing up, including word timings.'));
    const status = active ? (current ? `${current.model.name}: ${stageText(current)}` : finishing ? 'Finishing up' : 'Waiting to start') : title;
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
