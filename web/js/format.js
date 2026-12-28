export const NA = 'Not available';
const num = (x) => typeof x === 'number' && Number.isFinite(x);

export const pct = (x, digits = 1) => (num(x) ? `${(x * 100).toFixed(digits)}%` : NA);
export function fixed(x, digits = 2, unit = '') {
  if (!num(x)) return NA;
  // A small measured value must not read as zero.
  const step = 10 ** -digits;
  return x > 0 && x < step / 2 ? `under ${step.toFixed(digits)}${unit}` : `${x.toFixed(digits)}${unit}`;
}
export function gb(x) {
  if (!num(x)) return NA;
  if (x > 0 && x < 0.05) return 'under 0.1 GB';
  return `${x < 10 ? Math.round(x * 10) / 10 : Math.round(x)} GB`;
}
export const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;

export function when(iso) {
  const date = iso ? new Date(iso) : null;
  if (!date || Number.isNaN(date.getTime())) return NA;
  return date.toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}

export function duration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}

export const isHttps = (url) => typeof url === 'string' && url.startsWith('https://');
