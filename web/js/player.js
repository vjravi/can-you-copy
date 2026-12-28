// One audio element for the whole app, so only one thing ever plays.
import { announce } from './dom.js';

let current = null;

export function stop() {
  if (!current) return;
  const { audio, frame, button, label, onTick } = current;
  current = null;
  cancelAnimationFrame(frame);
  audio.pause();
  if (button) button.textContent = label;
  onTick?.(null);
}

/** Play url, or stop if this key is already playing. onTick gets 0..1, then null at the end. */
export function toggle(url, button, onTick, key = url) {
  const same = current?.key === key;
  stop();
  if (same) return;
  const audio = new Audio(url);
  const label = button.textContent;
  current = { audio, button, label, onTick, key, frame: 0 };
  button.textContent = 'Stop';
  const tick = () => {
    if (current?.audio !== audio) return;
    if (audio.duration > 0) current.onTick?.(Math.min(1, audio.currentTime / audio.duration));
    current.frame = requestAnimationFrame(tick);
  };
  audio.addEventListener('ended', stop);
  audio.play().then(tick, () => {
    if (current?.audio !== audio) return;
    stop();
    announce('This audio could not be played.');
    button.textContent = 'Cannot play';
  });
}

/** After a redraw, point the playing state at the new button and tick handler. */
export function rebind(key, button, onTick) {
  if (current?.key !== key) return;
  current.button = button;
  current.onTick = onTick;
  button.textContent = 'Stop';
}
