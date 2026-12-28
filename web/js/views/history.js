import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button, confirmIn, empty, loading } from '../components.js';
import { pct, plural, when, NA } from '../format.js';
import { state, languageName, noteRun, isActive, loadCharacters } from '../state.js';
import { dot } from './characters.js';

const COMPARE_LIMIT = 50;
let filter = ''; // character id, or all
let compareLanguage = null;
const details = new Map(); // finished runs never change their scores

const STATUS = { queued: 'Waiting', running: 'Running', done: 'Done', failed: 'Failed', cancelled: 'Cancelled' };

async function loadDetails(runs) {
  const queue = runs.filter((r) => !details.has(r.id));
  const worker = async () => {
    for (let r = queue.shift(); r; r = queue.shift()) details.set(r.id, await api.run(r.id));
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
  return runs.map((r) => details.get(r.id));
}

function comparison(runs, characters) {
  const root = h('section', { id: 'compare' });
  const done = runs.filter((r) => r.status === 'done');

  async function draw() {
    if (!done.length) return swap(root);
    const languages = [...new Set(done.map((r) => r.language))];
    if (!languages.includes(compareLanguage)) compareLanguage = done[0].language;
    const inLanguage = done.filter((r) => r.language === compareLanguage).slice(0, COMPARE_LIMIT);
    const picker = h('select', { id: 'compare-language', onchange: (e) => { compareLanguage = e.target.value; draw(); } },
      languages.map((code) => h('option', { value: code }, languageName(code))));
    picker.value = compareLanguage;
    const head = h('div', { class: 'row sp' }, h('h2', null, 'Across characters'), h('label', { class: 'f', for: 'compare-language' }, 'Language', picker));
    swap(root, head, loading('Comparing'));

    const full = await loadDetails(inLanguage);
    const models = new Map(); // id -> {name, byCharacter: Map id -> [wer]}
    for (const run of full) {
      for (const job of run.jobs) {
        if (job.task !== 'asr' || typeof job.metrics?.wer !== 'number') continue;
        const entry = models.get(job.model.id) || { name: job.model.name, by: new Map() };
        const list = entry.by.get(run.character.id) || [];
        list.push(job.metrics.wer);
        entry.by.set(run.character.id, list);
        models.set(job.model.id, entry);
      }
    }
    const people = characters.filter((c) => full.some((r) => r.character.id === c.id));
    if (!models.size) return swap(root, head, h('p', { class: 'note' }, 'No speech recognition scores in this language yet.'));
    const cell = (list) => (list
      ? h('span', null, pct(list.reduce((a, b) => a + b, 0) / list.length), h('span', { class: 'sub' }, plural(list.length, 'run')))
      : h('span', { class: 'note' }, 'Not tested'));
    swap(root, head,
      h('div', { class: 'scroll', tabindex: 0, role: 'region', 'aria-label': 'Comparison table' },
        h('table', { class: 'matrix' },
          h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Model'), people.map((c) => h('th', { scope: 'col' }, dot(c.color), ' ', c.name)))),
          h('tbody', null, [...models.values()].sort((a, b) => a.name.localeCompare(b.name)).map((m) =>
            h('tr', null, h('th', { scope: 'row' }, m.name), people.map((c) => h('td', null, cell(m.by.get(c.id))))))))),
      h('p', { class: 'note' }, `Average word error rate. Lower is better. Runs may use different sentences, so treat small gaps as noise.${done.filter((r) => r.language === compareLanguage).length > COMPARE_LIMIT ? ` Only the latest ${COMPARE_LIMIT} runs are included.` : ''}`));
  }

  draw().catch((error) => swap(root, h('p', { class: 'bad', role: 'alert' }, error.message)));
  return root;
}

export async function show(ctx) {
  ctx.setHero('History', 'Past tests, and how the same models did for each character.');
  await loadCharacters();
  let runs = (await api.runs()).sort((a, b) => b.created_at.localeCompare(a.created_at));
  if (!ctx.alive()) return;
  if (!state.characters.some((c) => c.id === filter)) filter = '';
  const holder = h('div');
  const list = h('section', { id: 'runs' });
  let compare = h('div');

  function row(run) {
    const active = isActive(run.status);
    const label = `${run.character.name}, ${when(run.created_at)}`;
    return h('li', { class: 'past', 'data-run': run.id },
      h('div', null, h('strong', null, dot(run.character.color), ' ', run.character.name), h('span', { class: 'sub' }, when(run.created_at))),
      h('div', null, h('span', null, languageName(run.language)), h('span', { class: 'sub' }, plural(run.model_count, 'model'))),
      h('div', null,
        h('span', { class: run.status === 'failed' ? 'bad' : '' }, STATUS[run.status] || run.status),
        h('span', { class: 'sub' }, run.best ? `Best: ${run.best.name}, ${pct(run.best.wer)} word error rate` : run.status === 'done' ? `Best score: ${NA.toLowerCase()}` : '')),
      h('div', { class: 'row' },
        h('a', { class: 'btn', id: `open-${run.id}`, href: `#/${active ? 'run' : 'results'}/${run.id}`, 'aria-label': `Open test, ${label}` }, 'Open'),
        button('Delete', () => {
          confirmIn(holder, `Delete the test from ${label}? Its results and clones are removed. Recordings are kept.`, 'Delete test', async () => {
            await api.deleteRun(run.id);
            runs = runs.filter((r) => r.id !== run.id);
            details.delete(run.id);
            if (state.latest?.id === run.id) {
              state.latest = null;
              const next = runs.find((r) => r.status === 'done');
              if (next) noteRun(await api.run(next.id));
              ctx.drawShell();
            }
            draw();
          });
          holder.scrollIntoView({ block: 'center' });
        }, { id: `delete-${run.id}`, 'aria-label': `Delete test, ${label}` })));
  }

  function draw() {
    const select = h('select', { id: 'who', onchange: (e) => { filter = e.target.value; draw(); } },
      h('option', { value: '' }, 'All characters'), state.characters.map((c) => h('option', { value: c.id }, c.name)));
    select.value = filter;
    const shown = runs.filter((r) => !filter || r.character.id === filter);
    swap(list,
      h('div', { class: 'row sp' }, h('h2', null, plural(shown.length, 'test')), h('label', { class: 'f', for: 'who' }, 'Character', select)),
      holder,
      shown.length ? h('ul', { class: 'pastlist' }, shown.map(row))
        : empty('No tests yet', 'Your past tests will be listed here.', h('a', { class: 'btn go', href: '#/new' }, 'Start a new test')));
    const next = comparison(runs, state.characters);
    compare.replaceWith(next);
    compare = next;
  }

  swap(ctx.main, list, compare);
  draw();
}
