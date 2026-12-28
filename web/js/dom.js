// Everything on screen is built here. Text is only ever added as text nodes, never parsed as HTML.
const SVG = 'http://www.w3.org/2000/svg';

function apply(el, props) {
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') el.setAttribute('class', value);
    else if (key === 'style') for (const [k, v] of Object.entries(value)) el.style.setProperty(k, v);
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key !== 'value' && key !== 'checked') el.setAttribute(key, value === true ? '' : value);
  }
}

function fill(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
}

export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  apply(el, props || {});
  fill(el, kids);
  if (props && 'value' in props) el.value = props.value ?? '';
  if (props && 'checked' in props) el.checked = !!props.checked;
  return el;
}

export function s(tag, props, ...kids) {
  const el = document.createElementNS(SVG, tag);
  apply(el, props || {});
  fill(el, kids);
  return el;
}

/** Replace the children of a node and keep keyboard focus and horizontal scroll where they were. */
export function swap(node, ...kids) {
  const active = document.activeElement;
  const focusId = active && node.contains(active) ? active.id : '';
  const scrolls = [...node.querySelectorAll('[data-keep-scroll]')].map((e) => [e.dataset.keepScroll, e.scrollLeft]);
  node.replaceChildren();
  fill(node, kids);
  for (const [key, left] of scrolls) {
    const e = node.querySelector(`[data-keep-scroll="${key}"]`);
    if (e) e.scrollLeft = left;
  }
  if (focusId) document.getElementById(focusId)?.focus({ preventScroll: true });
}

export function announce(text) {
  const live = document.getElementById('live');
  if (live.textContent !== text) live.textContent = text;
}
