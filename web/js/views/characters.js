// The character switcher: a voice you test with.
import { api } from '../api.js';
import { h, swap } from '../dom.js';
import { button, confirmIn, errorBox } from '../components.js';
import { plural } from '../format.js';
import { state, character, choose, loadCharacters } from '../state.js';

export const COLORS = ['#0f5663', '#b8432f', '#7a4fa3', '#2f7d4f', '#a86a12', '#3461a8'];
const NAMES = ['Petrol', 'Brick', 'Violet', 'Green', 'Amber', 'Blue'];
export const safeColor = (color) => (/^#[0-9a-f]{3,8}$/i.test(color) ? color : COLORS[0]);
export const dot = (color) => h('i', { class: 'dot', style: { background: safeColor(color) }, 'aria-hidden': 'true' });

export function switcher({ onChange }) {
  const root = h('div', { class: 'who' });
  const holder = h('div');
  let form = null; // "new" | "rename" | null

  async function done(id) {
    await loadCharacters();
    if (id) choose('characterId', id);
    onChange();
  }

  function editor() {
    const existing = form === 'rename' ? character() : null;
    let color = safeColor(existing?.color || COLORS[state.characters.length % COLORS.length]);
    const problem = h('div');
    const name = h('input', { id: 'char-name', type: 'text', maxlength: 80, required: true, autocomplete: 'off', value: existing?.name || '' });
    const close = () => {
      form = null;
      draw();
      document.getElementById(existing ? 'char-rename' : 'char-new')?.focus();
    };
    return h('form', {
      class: 'charform', onkeydown: (e) => e.key === 'Escape' && state.characters.length && close(),
      onsubmit: async (e) => {
        e.preventDefault();
        const value = name.value.trim();
        if (!value) return name.focus();
        try {
          const saved = existing
            ? await api.updateCharacter(existing.id, { name: value, color })
            : await api.createCharacter({ name: value, color });
          form = null;
          await done(saved.id);
        } catch (error) {
          swap(problem, errorBox(error.message));
        }
      },
    },
    h('label', { class: 'f', for: 'char-name' }, existing ? 'New name' : 'Name', name),
    h('fieldset', { class: 'swatches' }, h('legend', { class: 'sr' }, 'Color'),
      COLORS.map((c, i) => h('label', null,
        h('input', { type: 'radio', name: 'color', class: 'sr', id: `color-${i}`, checked: c === color, onchange: () => { color = c; } }),
        h('span', { style: { background: c } }, h('span', { class: 'sr' }, NAMES[i]))))),
    h('div', { class: 'row' },
      button(existing ? 'Save' : 'Create character', null, { kind: 'go', id: 'char-save', type: 'submit' }),
      state.characters.length > 0 && button('Cancel', close, { id: 'char-cancel' })),
    problem);
  }

  function draw() {
    const active = character();
    const none = !state.characters.length;
    if (none) form = 'new';
    swap(root,
      h('div', { class: 'row sp' },
        h('div', { class: 'row chips', role: 'group', 'aria-label': 'Character' },
          h('span', { class: 'note' }, 'Character'),
          state.characters.map((c) => h('button', {
            type: 'button', class: 'chip', id: `char-${c.id}`, 'aria-pressed': String(c.id === state.characterId),
            onclick: () => {
              if (c.id === state.characterId) return;
              choose('characterId', c.id);
              onChange();
            },
          }, dot(c.color), h('span', null, c.name))),
          !none && button('New character', () => { form = 'new'; draw(); document.getElementById('char-name').focus(); }, { id: 'char-new', kind: 'txt plain' })),
        active && h('div', { class: 'row' },
          button('Rename', () => { form = 'rename'; draw(); document.getElementById('char-name').focus(); }, { id: 'char-rename', kind: 'txt plain' }),
          button('Delete', () => confirmIn(holder,
            `Delete ${active.name}? This removes ${plural(active.set_count, 'recording set')}, ${plural(active.run_count, 'test run')} and their audio.`,
            'Delete character', async () => {
              await api.deleteCharacter(active.id);
              state.latest = null;
              await done();
            }), { id: 'char-delete', kind: 'txt plain' }))),
      none && h('p', { class: 'note' }, 'A character is a voice you test with, such as yourself. Create one to begin.'),
      form && editor(),
      holder);
  }

  draw();
  return root;
}
