import { api } from './api.js';
import { h, s, swap } from './dom.js';
import { gb } from './format.js';
import { stop } from './player.js';
import { state, loadCharacters, noteRun, isActive } from './state.js';
import { errorBox, loading } from './components.js';
import * as newTest from './views/new.js';
import * as models from './views/models.js';
import * as run from './views/run.js';
import * as results from './views/results.js';
import * as clones from './views/clones.js';
import * as history from './views/history.js';

const VIEWS = { new: newTest, models, run, results, clones, history };

const ICONS = {
  new: [s.bind(null, 'rect', { x: 9, y: 3, width: 6, height: 11, rx: 3 }), 'M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3'],
  models: ['M4 7h9M17 7h3M4 17h3M11 17h9', s.bind(null, 'circle', { cx: 15, cy: 7, r: 2 }), s.bind(null, 'circle', { cx: 9, cy: 17, r: 2 })],
  run: ['M8 5l11 7-11 7z'],
  results: ['M5 20v-7M12 20V5M19 20v-11'],
};
const STEPS = [
  ['new', 'Record or upload', 'Your audio and its transcript'],
  ['models', 'Choose models', 'Recognition and voice cloning'],
  ['run', 'Run the test', 'Everything on your computer'],
  ['results', 'View results', 'Compare, listen and rate'],
];

const el = (id) => document.getElementById(id);
let token = 0;
let route = { name: 'new', param: null };
let cleanups = [];

function parse() {
  const [name, param] = location.hash.replace(/^#\/?/, '').split('/');
  return VIEWS[name] ? { name, param: param ? decodeURIComponent(param) : null } : { name: 'new', param: null };
}

function target(name) {
  const latest = state.latest;
  if (name === 'models') return state.setId ? `#/models/${state.setId}` : null;
  if (name === 'run') return latest ? `#/run/${latest.id}` : null;
  if (name === 'results') return latest && (latest.asr || latest.active) ? `#/${latest.active ? 'run' : 'results'}/${latest.id}` : null;
  if (name === 'clones') return latest?.tts ? `#/clones/${latest.id}` : null;
  return `#/${name}`;
}

export function drawShell() {
  const here = route.name;
  const item = (name, label) => {
    const href = target(name);
    const current = name === here || (name === 'new' && (here === 'models' || here === 'run'));
    return href
      ? h('a', { id: `menu-${name}`, href, 'aria-current': current && 'page' }, label)
      : h('span', { id: `menu-${name}`, role: 'link', 'aria-disabled': 'true' }, label);
  };
  swap(el('menu'), item('new', 'New test'), item('results', 'Results'), item('clones', 'Voice clones'), item('history', 'History'));

  const step = here === 'clones' ? 'results' : here;
  const full = here === 'new';
  const icon = (name) => h('span', { class: 'ic' }, s('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' },
    ICONS[name].map((part) => (typeof part === 'string' ? s('path', { d: part }) : part()))));
  swap(el('rib'),
    full && h('h2', null, 'How it works'),
    h('ol', null, STEPS.map(([name, title, text]) => {
      const href = name === step ? `#/${route.name}${route.param ? `/${route.param}` : ''}` : target(name);
      const inner = [icon(name), h('span', null, h('strong', null, title), full && h('small', null, text))];
      return h('li', null, href
        ? h('a', { id: `step-${name}`, href, 'aria-current': name === step && 'step' }, inner)
        : h('span', { id: `step-${name}`, class: 'off' }, inner));
    })));
}

function setHero(title, text) {
  swap(el('hero'), h('h1', null, title), text && h('p', null, text));
  document.title = `${title} · Can You Copy`;
}

async function render() {
  const mine = ++token;
  cleanups.forEach((fn) => fn());
  cleanups = [];
  stop();
  const previous = route.name;
  route = parse();
  const main = el('main');
  main.replaceChildren(loading());
  if (route.name !== previous) el('hero').replaceChildren();
  drawShell();
  const ctx = {
    param: route.param,
    main,
    setHero,
    drawShell,
    alive: () => mine === token,
    onCleanup: (fn) => (mine === token ? cleanups.push(fn) : fn()),
  };
  try {
    await VIEWS[route.name].show(ctx);
  } catch (error) {
    if (!ctx.alive()) return;
    setHero(error.status === 404 ? 'Not found' : 'Something went wrong');
    swap(main, errorBox(error.message, render), h('p', null, h('a', { href: '#/new' }, 'Start a new test')));
  }
}

function footer() {
  const sys = state.system;
  const device = sys.accelerator === 'cuda' ? `NVIDIA GPU with ${gb(sys.gpu_memory_gb)}` : 'CPU';
  const hint = sys.gpu_unused ? ' This computer has an NVIDIA GPU that is not in use. To use it, start the app with ./start.sh and without --cpu.' : '';
  el('foot').textContent = `Your recordings stay on this computer. Running on ${device}, ${gb(sys.memory_total_gb)} of memory, ${gb(sys.disk_free_gb)} of disk free. Version ${sys.version}.${hint}`;
}

async function boot() {
  el('skip').addEventListener('click', (e) => {
    e.preventDefault();
    el('main').focus();
  });
  try {
    [state.system] = await Promise.all([api.system(), loadCharacters()]);
    const runs = await api.runs();
    const newest = [...runs].sort((a, b) => b.created_at.localeCompare(a.created_at));
    const active = newest.find((r) => r.status === 'running') || newest.find((r) => r.status === 'queued');
    const pick = active || newest.find((r) => r.status === 'done');
    if (pick) noteRun(await api.run(pick.id));
    // Reopening the app during a test goes straight back to it.
    if (active && isActive(active.status) && ['', '#/', '#/new'].includes(location.hash)) {
      replaceHash(`#/run/${active.id}`);
    }
  } catch (error) {
    setHero('The app is not reachable');
    swap(el('main'), errorBox(error.message, () => location.reload()));
    return;
  }
  footer();
  if (!state.system.languages.some((l) => l.code === state.language)) state.language = state.system.languages[0]?.code || 'en';
  window.addEventListener('hashchange', async () => {
    const heading = el('hero');
    window.scrollTo(0, 0);
    await render();
    // Move reading position to the new page for keyboard and screen reader users.
    if (!el('main').contains(document.activeElement)) {
      const h1 = heading.querySelector('h1');
      h1?.setAttribute('tabindex', '-1');
      h1?.focus({ preventScroll: true });
    }
  });
  render();
}

const replaceHash = (hash) => window.history.replaceState(null, '', hash);

boot();
