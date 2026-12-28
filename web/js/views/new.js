import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button, segmented, errorBox, loading } from '../components.js';
import * as player from '../player.js';
import { plural, when } from '../format.js';
import { state, character, choose, setDraft, setPick, loadCharacters } from '../state.js';
import { switcher } from './characters.js';
import { recordPanel } from './record.js';
import { uploadPanel, uploadReady, uploadHint, submitUpload } from './upload.js';

let reuseId = null; // an earlier set picked for this run

export async function show(ctx) {
  ctx.setHero('Test speech models with your own voice', 'See what each model hears, how sure it is, and how well it can sound like you.');
  const who = h('section', { class: 'tight' });
  const body = h('section');
  swap(ctx.main, who, body);
  let version = 0;
  let disposePanel = () => {};

  const refresh = () => {
    reuseId = null;
    state.setId = null;
    ctx.drawShell();
    who.replaceChildren(switcher({ onChange: refresh }));
    // Never leave the previous character's controls usable while the new ones load.
    disposePanel();
    swap(body);
    panel();
  };

  async function panel() {
    const mine = ++version;
    const person = character();
    if (!person) {
      disposePanel();
      return swap(body);
    }
    const language = state.language;
    const key = `${person.id}:${language}`;
    if (!body.childElementCount) swap(body, loading());

    const allSets = await api.sets(person.id);
    const sets = allSets.filter((x) => x.language === language && x.clip_count > 0);
    if (reuseId && !sets.some((x) => x.id === reuseId)) reuseId = null;
    const draftId = state.drafts[key];
    const loadId = reuseId || (allSets.some((x) => x.id === draftId) ? draftId : null);
    let set = loadId ? await api.set(loadId) : null;
    // The same sentences stay while a recording is under way. A new recording gets new ones.
    let pick = state.picks[key];
    if (!reuseId && pick?.set !== (set?.id ?? null)) {
      pick = { set: set?.id ?? null, sentences: (await api.prompts(language, person.id, pick?.sentences)).sentences };
    }
    if (mine !== version || !ctx.alive()) return;
    if (!reuseId) setPick(key, pick);
    if (!set) setDraft(key, null);

    disposePanel();
    const locked = !!reuseId;
    const tab = locked ? (set.source === 'upload' ? 'upload' : 'record') : state.tab;
    const clips = new Map((set?.clips || []).map((c) => [c.position, c]));
    const sentences = locked
      ? [...clips.values()].sort((a, b) => a.position - b.position).map((c) => c.transcript)
      : pick.sentences.map((text, i) => clips.get(i)?.transcript ?? text);
    // In an earlier set the positions may have gaps, so number its clips in order.
    const shown = locked
      ? new Map([...clips.values()].sort((a, b) => a.position - b.position).map((c, i) => [i, c]))
      : clips;

    const status = h('p', { class: 'note', id: 'hint' });
    const next = button('Choose models', proceed, { kind: 'go', id: 'to-models' });
    const failure = h('div');
    const uploading = tab === 'upload' && !locked;

    function update() {
      let ready;
      if (uploading) {
        ready = uploadReady();
        status.textContent = uploadHint();
      } else {
        ready = clips.size > 0;
        status.textContent = locked ? `Using ${plural(clips.size, 'earlier clip')}.`
          : !clips.size ? `0 of ${sentences.length} sentences recorded.`
            : clips.size < sentences.length ? `${clips.size} of ${sentences.length} sentences recorded. You can continue now, but more sentences give a fairer test.`
              : 'All set.';
      }
      next.disabled = !ready;
      if (!uploading) state.setId = ready ? set.id : null;
      ctx.drawShell();
    }

    async function proceed() {
      next.disabled = true;
      swap(failure);
      try {
        if (uploading) {
          status.textContent = 'Uploading…';
          state.setId = await submitUpload(person.id, language);
          await loadCharacters();
        } else state.setId = set.id;
        state.setOrigin = tab;
        location.hash = `#/models/${state.setId}`;
      } catch (error) {
        update();
        swap(failure, errorBox(error.message));
        next.disabled = false;
      }
    }

    async function save(position, blob, transcript) {
      if (!set) {
        const created = await api.createSet({ character_id: person.id, language, source: 'record' });
        set = { ...created, clips: [] };
        setDraft(key, set.id);
        setPick(key, { set: set.id, sentences });
      }
      const clip = await api.addClip(set.id, blob, `sentence-${position + 1}.wav`, transcript, position);
      clips.set(position, { ...clip, stamp: Date.now() });
    }

    async function retext(position, clip, text) {
      if (clip) {
        const saved = await api.updateClip(clip.id, text);
        shown.set(position, { ...clip, ...saved, stamp: clip.stamp });
      }
      sentences[position] = text;
      setPick(key, { set: set?.id ?? null, sentences });
    }

    const record = () => {
      const made = recordPanel({
        sentences, language, clips: shown, locked, save, retext,
        onFresh: () => { reuseId = null; panel(); },
        onNew: () => { player.stop(); setDraft(key, null); setPick(key, { set: 'replaced', sentences }); panel(); },
        onProgress: update,
      }, ctx);
      disposePanel = made.dispose;
      return made.node;
    };

    const panelNode = tab === 'upload' && locked
      ? h('div', { class: 'card reused' },
        h('ol', { class: 'files' }, [...shown.values()].map((c) => h('li', null,
          h('span', { class: 'fname', lang: language }, c.transcript),
          button('Play', (e) => player.toggle(c.audio_url, e.currentTarget), { id: `reuse-${c.id}` })))),
        button('Upload something new', () => { reuseId = null; panel(); }, { id: 'fresh' }))
      : uploading
        ? uploadPanel(key, language, () => queueMicrotask(update))
        : record();

    const languages = h('select', {
      id: 'language', value: language,
      onchange: (e) => {
        choose('language', e.target.value);
        reuseId = null;
        state.setId = null;
        panel();
      },
    }, state.system.languages.map((l) => h('option', { value: l.code }, l.name)));
    languages.value = language;

    const earlier = sets.filter((x) => x.id !== draftId || locked);
    const reuse = earlier.length > 0 && h('label', { class: 'f', for: 'reuse' }, 'Recordings',
      h('select', {
        id: 'reuse',
        onchange: (e) => {
          reuseId = e.target.value || null;
          state.setId = null;
          panel();
        },
      },
      h('option', { value: '' }, 'New'),
      earlier.map((x) => h('option', { value: x.id, selected: x.id === reuseId },
        `${plural(x.clip_count, 'clip')}, ${when(x.created_at)}`))));

    const consent = h('input', {
      type: 'checkbox', id: 'consent', checked: person.consent,
      onchange: async (e) => {
        try {
          await api.updateCharacter(person.id, { consent: e.target.checked });
          person.consent = e.target.checked;
        } catch (error) {
          e.target.checked = person.consent;
          swap(failure, errorBox(error.message));
        }
      },
    });

    swap(body,
      h('div', { class: 'row sp' },
        segmented('tab', [['record', 'Record'], ['upload', 'Upload']], tab, (value) => {
          choose('tab', value);
          reuseId = null;
          state.setId = null;
          panel();
        }, 'Audio source'),
        h('div', { class: 'row' }, reuse, h('label', { class: 'f', for: 'language' }, 'Language', languages))),
      panelNode,
      h('div', { class: 'row sp' },
        h('div', null,
          h('label', { class: 'f', for: 'consent' }, consent, 'This is my voice, or I have permission to clone it'),
          h('p', { class: 'note indent' }, 'Only needed for voice cloning. Speech recognition works without it.')),
        next),
      status, failure);
    update();
  }

  refresh();
}
