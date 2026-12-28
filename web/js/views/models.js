import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button, errorBox, empty } from '../components.js';
import { gb, plural, when, isHttps, NA } from '../format.js';
import { state, languageName, setDraft, noteRun } from '../state.js';

const CONFIDENCE = {
  word: 'Word confidence', derived: 'Derived from token logprobs',
  none: 'No confidence scores', todo: 'Scores not read yet',
};
const STATUS = { tested: 'Tested', compatible: 'Not tested yet', unsupported: 'Not supported' };
const FIT = { fits: ['Fits', 'good'], slow: ['Slow', ''], wont_fit: ["Won't fit", 'bad'], unknown: ['Fit not known', 'note'] };

export async function show(ctx) {
  if (!ctx.param) {
    location.replace('#/new');
    return;
  }
  const set = await api.set(ctx.param);
  const language = set.language;
  const [characters, system, first, refreshed] = await Promise.all([
    api.characters(), api.system(), api.models(language), api.refreshInfo(),
  ]);
  if (!ctx.alive()) return;
  state.system = system;
  state.characters = characters;
  state.setId = set.id;
  ctx.drawShell();
  const person = characters.find((c) => c.id === set.character_id);
  ctx.setHero('Choose your models', `The recommended set for ${languageName(language)} is already selected.`);

  let models = first;
  let lastRefresh = refreshed.fetched_at;
  let search = '';
  const accepted = new Set();
  const forced = new Set(); // too large, but the user wants to try
  const usable = (m) => m.status !== 'unsupported' && (m.task === 'asr' || person.consent);
  const recommended = () => new Set(models.filter((m) => m.recommended && usable(m) && m.fit.state !== 'wont_fit').map((m) => m.id));
  const selection = (state.selection[language] ||= recommended());
  const chosen = () => models.filter((m) => selection.has(m.id) && usable(m) && (m.fit.state !== 'wont_fit' || forced.has(m.id)));

  const lists = h('div', { class: 'lists' });
  const foot = h('div', { class: 'foot' });
  const tools = h('div', { class: 'tools' });
  const report = h('div', { 'aria-live': 'polite' });

  async function reload() {
    models = await api.models(language);
    draw();
  }

  function row(model) {
    const off = !usable(model);
    const tooBig = model.fit.state === 'wont_fit';
    const locked = off || (tooBig && !forced.has(model.id));
    const id = `model-${model.id}`;
    const [fit, tone] = FIT[model.fit.state] || FIT.unknown;
    const on = selection.has(model.id) && !locked;
    const facts = [
      model.downloaded ? 'Downloaded' : model.download_gb === null ? 'Size not known' : `${gb(model.download_gb)} download`,
      model.memory_gb !== null && `about ${gb(model.memory_gb)} memory`,
    ].filter(Boolean).join(', ');
    return h('div', { class: `mod${off ? ' off' : ''}`, 'data-model': model.id },
      h('input', {
        type: 'checkbox', id, checked: on, disabled: locked,
        onchange: (e) => {
          if (e.target.checked) selection.add(model.id);
          else selection.delete(model.id);
          draw();
        },
      }),
      h('label', { for: id }, h('strong', null, model.name)),
      h('div', { class: 'about' }, model.summary || model.id),
      h('div', null, h('span', null, model.license || 'License not stated'), h('span', { class: 'sub' }, facts)),
      h('div', null,
        h('span', null, model.task === 'tts' ? `${languageName(language)} cloning` : CONFIDENCE[model.confidence] || NA),
        h('span', { class: 'sub' }, h('span', { class: `badge ${model.status}` }, STATUS[model.status] || model.status),
          model.gated && ' Gated', model.restricted && ' Restricted license')),
      h('div', null, h('span', { class: tone }, fit), model.fit.reason && h('span', { class: 'sub' }, model.fit.reason)),
      h('div', { class: 'extra' },
        h('a', { href: `https://huggingface.co/${model.id.split('/').map(encodeURIComponent).join('/')}`, target: '_blank', rel: 'noopener noreferrer' }, model.id),
        model.evidence && h('span', null, ' · ', model.evidence.text, model.evidence.date ? ` (${model.evidence.date})` : '',
          isHttps(model.evidence.url) && h('a', { href: model.evidence.url, target: '_blank', rel: 'noopener noreferrer' }, ' Source')),
        model.gated && !system.has_hf_token && h('p', { class: 'bad' }, 'This model needs a Hugging Face token. Set HF_TOKEN before starting the app.'),
        tooBig && !off && h('label', { class: 'f' }, h('input', {
          type: 'checkbox', id: `force-${model.id}`, checked: forced.has(model.id),
          onchange: (e) => {
            if (e.target.checked) forced.add(model.id);
            else {
              forced.delete(model.id);
              selection.delete(model.id);
            }
            draw();
          },
        }), 'Let me try it anyway'),
        on && model.restricted && h('label', { class: 'f accept' }, h('input', {
          type: 'checkbox', id: `accept-${model.id}`, checked: accepted.has(model.id),
          onchange: (e) => {
            if (e.target.checked) accepted.add(model.id);
            else accepted.delete(model.id);
            draw();
          },
        }), `I have read and accept the license of ${model.name}`),
        model.origin !== 'bundled' && button('Remove from list', async () => {
          try {
            await api.removeModel(model.id);
            selection.delete(model.id);
            await reload();
          } catch (error) {
            swap(report, errorBox(error.message));
          }
        }, { id: `remove-${model.id}`, kind: 'txt plain' })));
  }

  function group(task, title, note) {
    const needle = search.trim().toLowerCase();
    const all = models.filter((m) => m.task === task &&
      (!needle || `${m.id} ${m.name} ${m.license} ${m.summary}`.toLowerCase().includes(needle)));
    const supported = all.filter((m) => m.status !== 'unsupported');
    const unsupported = all.filter((m) => m.status === 'unsupported');
    return h('section', { 'aria-label': title },
      h('div', null, h('h2', null, title), note),
      supported.length ? h('div', null, supported.map(row))
        : h('p', { class: 'note' }, needle ? 'No models match your search.' : `No supported models for ${languageName(language)} yet.`),
      unsupported.length > 0 && h('details', { id: `unsupported-${task}`, open: needle !== '' },
        h('summary', null, `Not supported (${unsupported.length})`), h('div', null, unsupported.map(row))));
  }

  async function allowCloning(e) {
    try {
      await api.updateCharacter(person.id, { consent: e.target.checked });
      person.consent = e.target.checked;
      for (const m of models) if (m.task === 'tts' && m.recommended && m.fit.state !== 'wont_fit') selection.add(m.id);
    } catch (error) {
      swap(report, errorBox(error.message));
    }
    draw();
  }

  function footer() {
    const picked = chosen();
    const needed = picked.filter((m) => !m.downloaded);
    const total = needed.reduce((sum, m) => sum + (m.download_gb || 0), 0);
    const unknown = needed.filter((m) => m.download_gb === null).length;
    const unaccepted = picked.filter((m) => m.restricted && !accepted.has(m.id));
    const short = total > system.disk_free_gb;
    const start = button('Run the test', async () => {
      start.disabled = true;
      try {
        const run = await api.createRun({
          set_id: set.id, model_ids: picked.map((m) => m.id),
          language_mode: state.detect ? 'detect' : 'set',
          override_fit: picked.some((m) => m.fit.state === 'wont_fit'),
          accepted_licenses: unaccepted.length ? [] : picked.filter((m) => m.restricted).map((m) => m.id),
        });
        // The draft has been used, so the next test starts with a clean set.
        const key = `${set.character_id}:${language}`;
        if (state.drafts[key] === set.id) setDraft(key, null);
        noteRun(run);
        location.hash = `#/run/${run.id}`;
      } catch (error) {
        swap(report, errorBox(error.message));
        report.scrollIntoView({ block: 'center' });
        start.disabled = false;
      }
    }, { kind: 'go', id: 'start', disabled: !picked.length || unaccepted.length > 0 });
    return h('div', { class: 'row sp' },
      h('div', null,
        h('span', { id: 'total' }, `${plural(picked.length, 'model')}, `,
          total || unknown ? `about ${gb(total)} to download` : 'nothing to download',
          unknown ? `, plus ${unknown} of unknown size` : '', `. ${gb(system.disk_free_gb)} free on disk.`),
        short && h('p', { class: 'bad' }, 'This may not fit on your disk. Choose fewer or smaller models.'),
        unaccepted.length > 0 && h('p', { class: 'bad' }, `Accept the license of ${unaccepted.map((m) => m.name).join(', ')} to continue.`)),
      start);
  }

  // Said only when the list itself shows it: the preselected models are not the slow ones.
  function lightSet() {
    const asr = models.filter((m) => m.task === 'asr' && usable(m));
    const picked = asr.filter((m) => m.recommended);
    const slower = asr.find((m) => !m.recommended && m.fit.state === 'slow');
    if (!picked.length || !slower || picked.some((m) => m.fit.state === 'slow')) return null;
    return h('p', { class: 'notice', id: 'light-set' },
      `A light set is preselected. Larger, more accurate models are listed below. ${slower.fit.reason}`);
  }

  function draw() {
    swap(lists,
      lightSet(),
      group('asr', 'Speech recognition', h('p', { class: 'note' }, 'Includes how each model reports confidence.')),
      group('tts', 'Voice cloning', person.consent ? h('p', { class: 'note' }, 'Each model learns your voice from one of your clips, then says a new sentence you have not recorded.')
        : h('div', { class: 'notice' },
          h('p', null, `Voice cloning needs permission for ${person.name}. Speech recognition works without it.`),
          h('label', { class: 'f', for: 'consent' }, h('input', { type: 'checkbox', id: 'consent', checked: false, onchange: allowCloning }),
            'This is my voice, or I have permission to clone it'))));
    swap(foot, footer());
  }

  const sort = h('select', { id: 'sort' },
    [['trending', 'Trending'], ['downloads', 'Most downloaded'], ['likes', 'Most liked']].map(([v, t]) => h('option', { value: v }, t)));
  if (refreshed.sort) sort.value = refreshed.sort;
  const stamp = h('span', { class: 'note', id: 'stamp' });
  const showStamp = () => { stamp.textContent = lastRefresh ? `Last refreshed ${when(lastRefresh)}` : 'Showing the built-in list. Not refreshed yet.'; };
  showStamp();

  const refresh = button('Refresh from Hugging Face', async () => {
    refresh.disabled = true;
    refresh.textContent = 'Refreshing…';
    swap(report);
    try {
      const result = await api.refresh(sort.value, 25);
      lastRefresh = result.fetched_at;
      showStamp();
      await reload();
      swap(report, h('p', { class: 'good', id: 'refresh-result' }, `${result.added} added, ${result.updated} updated, ${result.runnable} can run here.`));
    } catch (error) {
      swap(report, errorBox(`${error.message} Your current list is unchanged.`));
    }
    refresh.disabled = false;
    refresh.textContent = 'Refresh from Hugging Face';
  }, { id: 'refresh' });

  const addId = h('input', { id: 'add-id', type: 'text', placeholder: 'owner/model-name', autocomplete: 'off', spellcheck: 'false' });
  const addTask = h('select', { id: 'add-task', 'aria-label': 'Kind of model' },
    h('option', { value: 'asr' }, 'Speech recognition'), h('option', { value: 'tts' }, 'Voice cloning'));
  const adder = h('form', {
    class: 'row', onsubmit: async (e) => {
      e.preventDefault();
      const id = addId.value.trim();
      if (!id) return addId.focus();
      swap(report, h('p', { class: 'note' }, 'Looking up the model…'));
      try {
        const added = await api.addModel(id, addTask.value);
        addId.value = '';
        await reload();
        const speaks = !added.languages || added.languages.includes(language);
        swap(report, h('p', { class: added.status === 'unsupported' || !speaks ? 'bad' : 'good', id: 'add-result' },
          added.status === 'unsupported' ? `Added ${added.name}, but no adapter supports it yet.`
            : speaks ? `Added ${added.name}.`
              : `Added ${added.name}. It is not listed here because it does not support ${languageName(language)}.`));
      } catch (error) {
        swap(report, errorBox(error.message));
      }
    },
  }, h('label', { class: 'f', for: 'add-id' }, 'Add by name', addId), addTask, button('Add', null, { id: 'add', type: 'submit' }));

  tools.append(
    h('div', { class: 'row sp' },
      h('label', { class: 'f', for: 'search' }, 'Search', h('input', {
        type: 'search', id: 'search', placeholder: 'Name or license', oninput: (e) => { search = e.target.value; draw(); },
      })),
      button('Use recommended set', () => {
        selection.clear();
        recommended().forEach((id) => selection.add(id));
        draw();
      }, { id: 'recommended' })),
    h('div', { class: 'row' }, h('label', { class: 'f', for: 'sort' }, 'Sort by', sort), refresh, stamp),
    adder, report);

  if (!models.length) {
    swap(ctx.main, h('section', null, tools, empty('No models yet', 'Refresh from Hugging Face or add one by name.')));
    return;
  }
  const detect = h('label', { class: 'f', for: 'detect' }, h('input', {
    type: 'checkbox', id: 'detect', checked: state.detect, onchange: (e) => { state.detect = e.target.checked; },
  }), 'Let models detect the language themselves');
  swap(ctx.main, h('section', null, tools), lists, detect, foot);
  draw();
}
