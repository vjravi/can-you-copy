import { s } from './dom.js';

/** Bars from real peaks (0..1). The SVG stretches to the width of its box. */
export function waveform(peaks, label) {
  const bars = peaks.map((peak, i) => {
    const height = Math.max(2, Math.min(1, peak) * 92);
    return s('rect', { x: i * 5, y: 50 - height / 2, width: 2.6, height, rx: 1.2 });
  });
  return s('svg', {
    viewBox: `0 0 ${Math.max(1, peaks.length) * 5} 100`, preserveAspectRatio: 'none',
    fill: 'currentColor', role: 'img', 'aria-label': label,
  }, bars);
}
