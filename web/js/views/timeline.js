// Places words under the waveform and keeps them readable.

const ctx = document.createElement('canvas').getContext('2d');

export function textWidth(text, bold = false) {
  ctx.font = `${bold ? 600 : 400} 14px "Hanken Grotesk", system-ui, sans-serif`;
  return ctx.measureText(text).width + 14;
}

/** Heard words and missed words of one clip, in reading order, each with its reference position. */
export function sequence(clip) {
  const missedAfter = new Map();
  for (const m of clip.missed || []) {
    const at = m.after_word ?? -1;
    if (!missedAfter.has(at)) missedAfter.set(at, []);
    missedAfter.get(at).push(m);
  }
  const out = [];
  let ref = 0;
  const addMissed = (at) => {
    for (const m of missedAfter.get(at) || []) {
      out.push({ missed: true, text: m.ref, refIndex: m.ref_index ?? ref });
      ref += 1;
    }
    missedAfter.delete(at);
  };
  addMissed(-1);
  (clip.words || []).forEach((word, index) => {
    out.push({ word, index, text: word.text.trim(), refIndex: word.op === 'ins' ? null : ref });
    if (word.op !== 'ins') ref += 1;
    addMissed(index);
  });
  for (const at of [...missedAfter.keys()]) addMissed(at);
  return out;
}

/** Start and end in seconds. The end is null when the model gave only a start. */
export const timeOf = (word, mode) => {
  const t = mode === 'aligned' ? word.aligned : word.native;
  return t && typeof t.start === 'number' ? t : null;
};

export const timed = (items, mode) => items.some((i) => i.word) && items.every((i) => i.missed || timeOf(i.word, mode));

/** Pixels per second that give most words room for their own text. */
export function scale(lanes, mode, seconds, label) {
  let pps = Math.max(134, 620 / Math.max(seconds, 0.5));
  for (const items of lanes) {
    if (!timed(items, mode)) continue;
    const words = items.filter((i) => i.word);
    for (let i = 0; i < words.length - 1; i += 1) {
      const gap = timeOf(words[i + 1].word, mode).start - timeOf(words[i].word, mode).start;
      if (gap > 0.08) pps = Math.max(pps, Math.min(300, label(words[i]) / gap));
    }
  }
  return pps;
}

/** Left and width in pixels for each item. Never lets two words overlap. */
export function place(items, mode, pps, label) {
  let cursor = 0;
  return items.map((item) => {
    const width = label(item);
    const time = item.missed ? null : timeOf(item.word, mode);
    const left = time ? Math.max(time.start * pps, cursor) : cursor;
    const box = { item, left, width: typeof time?.end === 'number' ? Math.max(time.end * pps - left, width) : width };
    cursor = left + box.width + 2;
    return box;
  });
}
