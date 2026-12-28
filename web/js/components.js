import { h } from './dom.js';

export function button(label, onClick, { kind = '', id, disabled = false, ...rest } = {}) {
  return h('button', { type: 'button', class: `btn ${kind}`.trim(), id, disabled, onclick: onClick, ...rest }, label);
}

/** Segmented control. options: [[value, label]] */
export function segmented(name, options, current, onPick, label) {
  return h('span', { class: 'seg', role: 'group', 'aria-label': label },
    options.map(([value, text]) =>
      h('button', {
        type: 'button', id: `seg-${name}-${value}`, 'aria-pressed': String(value === current),
        onclick: () => value !== current && onPick(value),
      }, text)));
}

export const loading = (text = 'Loading') => h('p', { class: 'note loading', role: 'status' }, `${text}…`);

export function errorBox(message, retry) {
  return h('div', { class: 'alert', role: 'alert' },
    h('p', null, message),
    retry && button('Try again', retry, { id: 'retry' }));
}

export function empty(title, text, ...actions) {
  return h('div', { class: 'empty' }, h('h2', null, title), h('p', { class: 'note' }, text), h('div', { class: 'row' }, actions));
}

/** In-page confirmation shown inside a holder element. */
export function confirmIn(holder, text, yesLabel, onYes) {
  const trigger = document.activeElement;
  const close = () => {
    holder.replaceChildren();
    trigger?.focus?.();
  };
  const yes = button(yesLabel, async () => {
    yes.disabled = true;
    try {
      await onYes();
      holder.replaceChildren();
    } catch (error) {
      holder.replaceChildren(errorBox(error.message));
    }
  }, { kind: 'danger', id: 'confirm-yes' });
  const no = button('Keep it', close, { id: 'confirm-no' });
  holder.replaceChildren(h('div', {
    class: 'confirm', role: 'alertdialog', 'aria-label': text,
    onkeydown: (e) => e.key === 'Escape' && close(),
  }, h('p', null, text), h('div', { class: 'row' }, yes, no)));
  no.focus();
}
