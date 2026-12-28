// Upload panel: audio files plus one transcript line per file.
import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button } from '../components.js';
import { plural } from '../format.js';

const MAX_FILES = 10;
const MAX_BYTES = 50 * 1024 * 1024;
const AUDIO = /\.(wav|mp3|m4a|mp4|aac|flac|ogg|oga|opus|webm|aiff?)$/i;

// Kept while you move around the app; a reload forgets it.
const draft = { owner: null, files: [], text: '' };

export const lines = () => draft.text.split('\n').map((l) => l.trim()).filter(Boolean);

export function uploadHint() {
  const files = draft.files.length;
  const text = lines().length;
  if (!files) return 'Add your audio files to begin.';
  if (files !== text) return `${plural(files, 'file')} and ${plural(text, 'transcript line')}. Add one line for each file.`;
  return 'Files and transcript match.';
}

export const uploadReady = () => draft.files.length > 0 && draft.files.length === lines().length;

/** Create a set from the chosen files. Removes it again if any file is refused. */
export async function submitUpload(characterId, language) {
  const set = await api.createSet({ character_id: characterId, language, source: 'upload' });
  const transcripts = lines();
  try {
    for (const [i, file] of draft.files.entries()) {
      try {
        await api.addClip(set.id, file, file.name, transcripts[i], i);
      } catch (error) {
        throw new Error(`${file.name}: ${error.message}`);
      }
    }
  } catch (error) {
    await api.deleteSet(set.id).catch(() => {});
    throw error;
  }
  draft.files = [];
  draft.text = '';
  return set.id;
}

export function uploadPanel(owner, language, onChange) {
  if (draft.owner !== owner) Object.assign(draft, { owner, files: [], text: '' });
  const root = h('div', { class: 'card up' });
  let problem = '';

  function add(list) {
    const audio = [...list].filter((f) => f.type.startsWith('audio/') || AUDIO.test(f.name));
    const fits = audio.filter((f) => f.size <= MAX_BYTES)
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    problem = '';
    if (!audio.length) problem = 'Those are not audio files. Try WAV, MP3, M4A, FLAC or OGG.';
    else if (fits.length < audio.length) problem = 'Files over 50 MB were left out.';
    if (draft.files.length + fits.length > MAX_FILES) problem = `Only ${MAX_FILES} files can be used at once.`;
    draft.files = [...draft.files, ...fits].slice(0, MAX_FILES);
    draw();
  }

  function move(from, to) {
    const [file] = draft.files.splice(from, 1);
    draft.files.splice(to, 0, file);
    draw();
  }

  const transcript = h('textarea', {
    id: 'transcript', lang: language, placeholder: 'Type or paste what is said, one line per file', value: draft.text,
    oninput: (e) => {
      draft.text = e.target.value;
      draw();
      onChange();
    },
  });

  const left = h('div');
  function draw() {
    const texts = lines();
    swap(left,
      h('h3', null, 'Audio'),
      h('label', {
        class: 'drop', for: 'files',
        ondragover: (e) => { e.preventDefault(); e.currentTarget.classList.add('over'); },
        ondragleave: (e) => e.currentTarget.classList.remove('over'),
        ondrop: (e) => { e.preventDefault(); e.currentTarget.classList.remove('over'); add(e.dataTransfer.files); },
      },
      h('input', { type: 'file', id: 'files', accept: 'audio/*', multiple: true, onchange: (e) => add(e.target.files) }),
      h('span', null, h('b', { class: 'good' }, 'Choose audio files'), ' or drop them here', h('br'),
        h('span', { class: 'note' }, `One sentence per file, up to ${MAX_FILES} files`))),
      problem && h('p', { class: 'bad', role: 'alert' }, problem),
      draft.files.length > 0 && h('ol', { class: 'files' }, draft.files.map((file, i) => h('li', null,
        h('span', { class: 'fname' }, h('b', null, `${i + 1}. ${file.name}`),
          h('small', { class: texts[i] ? 'note' : 'bad', lang: language }, texts[i] || 'No transcript line yet')),
        h('span', { class: 'fbtns' },
          button('↑', () => move(i, i - 1), { id: `up-${i}`, kind: 'mini', disabled: i === 0, 'aria-label': `Move ${file.name} up` }),
          button('↓', () => move(i, i + 1), { id: `down-${i}`, kind: 'mini', disabled: i === draft.files.length - 1, 'aria-label': `Move ${file.name} down` }),
          button('✕', () => { draft.files.splice(i, 1); problem = ''; draw(); }, { id: `remove-${i}`, kind: 'mini', 'aria-label': `Remove ${file.name}` }))))));
    onChange();
  }

  const fromText = h('input', {
    type: 'file', id: 'textfile', accept: '.txt,text/plain', class: 'sr',
    onchange: async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      draft.text = (await file.slice(0, 20000).text()).replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
      transcript.value = draft.text;
      e.target.value = '';
      draw();
    },
  });

  root.append(left, h('div', null,
    h('h3', null, h('label', { for: 'transcript' }, 'Transcript')),
    transcript,
    h('label', { class: 'btn filebtn', for: 'textfile' }, fromText, 'Load a .txt file'),
    h('p', { class: 'note' }, 'Keep the lines in the same order as the files. The models are scored against this text.')));
  draw();
  return root;
}
