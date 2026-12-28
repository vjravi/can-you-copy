// A small in-memory stand-in for the API in docs/TECHNICAL.md, for frontend work and tests.
// Usage: PORT=8765 node tests/e2e/mock-server.js
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const WEB = resolve(fileURLToPath(new URL('../../web', import.meta.url)));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
const CSP = "default-src 'self'; object-src 'none'; base-uri 'none'";
const LANGUAGES = [['en', 'English'], ['de', 'German'], ['fr', 'French']].map(([code, name]) => ({ code, name }));
const PROMPTS = {
  en: ['Please call Stella about the quarterly report before Thursday afternoon.', 'The weather in Edinburgh changed quickly, so we took the earlier train.', 'Could you copy the last message and read it back to me?', 'Her thorough research through the archives took almost the whole winter.', 'I would rather record this once than explain it twice.'],
  de: ['Bitte schicken Sie mir die Unterlagen noch vor Donnerstagnachmittag.', 'Das Wetter in München änderte sich schnell, also nahmen wir den früheren Zug.', 'Können Sie die letzte Nachricht wiederholen und langsam vorlesen?', 'Die Geschwindigkeitsbegrenzung auf der Straße gilt erst ab morgen früh.', 'Ich möchte das lieber einmal aufnehmen als zweimal erklären.'],
};

const model = (id, name, task, extra) => ({
  id, name, task, summary: 'Test model', adapter: 'fake', env: 'main', status: 'tested', origin: 'bundled', languages: null, params: null,
  download_gb: 1.2, memory_gb: 2, license: 'Apache-2.0', restricted: false, gated: false, downloads: 10, likes: 1, revision: 'abc',
  confidence: task === 'asr' ? 'word' : 'none', boundaries: 'native', evidence: null, downloaded: false, recommended: true,
  fit: { state: 'fits', reason: 'Needs about 2 GB' }, ...extra,
});

export function createMock({ jobSeconds = 0.4 } = {}) {
  let n = 0;
  const id = () => `id${String(++n).padStart(10, '0')}`;
  const now = () => new Date(Date.now() + n).toISOString();
  const db = { characters: [], sets: [], clips: new Map(), runs: [], clones: [], refreshed: { fetched_at: null, sort: null }, failRefresh: false, asked: 0 };
  const models = [
    model('openai/whisper-small', 'Whisper small', 'asr', { evidence: { text: 'Published error rate', url: 'https://huggingface.co/openai/whisper-small', date: '2026-01-01' } }),
    model('cohere/transcribe-nano', 'Cohere Nano', 'asr', { confidence: 'derived' }),
    model('qwen/asr-noconf', 'Qwen ASR', 'asr', { confidence: 'none', status: 'compatible', recommended: false }),
    model('big/huge-asr', 'Huge ASR', 'asr', { recommended: false, memory_gb: 60, fit: { state: 'wont_fit', reason: 'Needs about 60 GB' } }),
    model('big/slow-asr', 'Large ASR', 'asr', { recommended: false, memory_gb: 6, fit: { state: 'slow', reason: 'Runs on a CPU, but expect a long wait.' } }),
    model('lic/restricted-asr', 'Restricted ASR', 'asr', { recommended: false, restricted: true, license: 'Research only' }),
    model('odd/unknown-asr', 'Unknown ASR', 'asr', { recommended: false, status: 'unsupported', adapter: null, download_gb: null, origin: 'huggingface' }),
    model('qwen/tts-base', 'Qwen TTS', 'tts'),
    model('open/vox', 'Vox', 'tts'),
  ];

  const setView = (set, withClips) => {
    const clips = [...db.clips.values()].filter((c) => c.set_id === set.id).sort((a, b) => a.position - b.position);
    return { ...set, clip_count: clips.length, duration_s: clips.reduce((s, c) => s + c.duration_s, 0), ...(withClips && { clips: clips.map(clipView) }) };
  };
  const clipView = (c) => ({ id: c.id, position: c.position, transcript: c.transcript, duration_s: c.duration_s, audio_url: `/api/clips/${c.id}/audio` });
  const characterView = (c) => ({ ...c, set_count: db.sets.filter((s) => s.character_id === c.id).length, run_count: db.runs.filter((r) => r.character_id === c.id).length });

  function asrResult(job, clips) {
    const noconf = job.model.confidence === 'none';
    let total = { sub: 0, del: 0, ins: 0, words: 0 };
    const out = clips.map((clip, ci) => {
      const ref = clip.transcript.split(/\s+/).filter(Boolean);
      const norm = (w) => w.toLowerCase().replace(/[^\p{L}\p{N}'-]/gu, '');
      const words = [];
      const missed = [];
      const errors = { sub: 0, del: 0, ins: 0 };
      const step = clip.duration_s / (ref.length + 1);
      ref.forEach((w, i) => {
        const bad = ci === 0 && i === 2 && job.position < 2;
        if (ci === 0 && i === 4 && job.position === 1) {
          errors.del += 1;
          missed.push({ ref: w, ref_index: i, after_word: words.length - 1 });
          return;
        }
        const text = bad ? `${w}x` : w;
        const confidence = noconf ? null : bad ? 0.34 : 0.93;
        if (bad) errors.sub += 1;
        const native = job.position === 2 ? null : { start: step * i, end: i === ref.length - 1 ? null : step * i + step * 0.9 };
        words.push({
          text, norm: norm(text), confidence, tokens: noconf ? null : [{ text: ` ${text}`, logprob: Math.log(confidence) }],
          native, aligned: { start: step * i + 0.01, end: step * i + step * 0.9 }, op: bad ? 'sub' : 'ok', ref: w,
        });
      });
      total = { sub: total.sub + errors.sub, del: total.del + errors.del, ins: 0, words: total.words + ref.length };
      const wer = (errors.sub + errors.del) / ref.length;
      return { clip_id: clip.id, text: words.map((w) => w.text).join(' '), language: null, wer, cer: wer / 3, errors, ref_words: ref.length, words, missed };
    });
    const errs = total.sub + total.del;
    const wer = errs / total.words;
    return {
      result: { clips: out },
      metrics: {
        wer, wer_low: wer / 2, wer_high: Math.min(1, wer * 2 + 0.02), cer: wer / 3, errors: { sub: total.sub, del: total.del, ins: 0, total: errs }, ref_words: total.words,
        load_s: 1.5, inference_s: 2, audio_s: 10, realtime_factor: 0.2, peak_memory_gb: null, device: 'cpu', mean_confidence: noconf ? null : 0.9, language_correct: null,
      },
    };
  }

  // Jobs move on with the clock: one at a time, jobSeconds each.
  function advance(run) {
    if (run.status !== 'queued' && run.status !== 'running') return;
    const elapsed = (Date.now() - run.startedMs) / 1000;
    run.status = 'running';
    run.started_at ||= new Date().toISOString();
    run.jobs.forEach((job, i) => {
      if (job.status === 'done' || job.status === 'failed') return;
      const t = elapsed / jobSeconds - i;
      if (t < 0) return;
      if (t < 1) {
        Object.assign(job, { status: 'running', stage: t < 0.3 ? 'loading' : 'running', progress: t });
      } else if (job.model.id.includes('restricted')) {
        Object.assign(job, { status: 'failed', message: 'Not enough memory. Choose a smaller model.' });
      } else {
        Object.assign(job, { status: 'done', stage: null, progress: 1 });
        if (job.task === 'asr') Object.assign(job, asrResult(job, run.clips));
        else {
          const count = db.clones.filter((c) => c.run_id === run.id).length;
          db.clones.push({ id: id(), run_id: run.id, label: `Voice ${'ABCDEF'[count]}`, model: job.model.name, similarity: 0.8, misheard: count, realtime_factor: 3.1, duration_s: 2, rating: { like_me: null, natural: null, overall: null, notes: '' } });
          job.result = { secret: true };
        }
      }
    });
    if (run.jobs.every((j) => j.status === 'done' || j.status === 'failed')) {
      // Long enough for the page, which asks once a second, to show this step.
      if (run.jobs.some((j) => j.task === 'asr' && j.status === 'done') && elapsed < run.jobs.length * jobSeconds + 1.5) {
        run.stage = 'aligning';
        return;
      }
      run.stage = null;
      run.status = run.jobs.some((j) => j.status === 'done') ? 'done' : 'failed';
      run.error = run.status === 'failed' ? 'No model finished. See the message next to each model.' : null;
      run.finished_at = now();
    }
  }

  function summary(run) {
    advance(run);
    const best = run.jobs.filter((j) => j.task === 'asr' && j.status === 'done').sort((a, b) => a.metrics.wer - b.metrics.wer)[0];
    const c = db.characters.find((x) => x.id === run.character_id);
    return {
      id: run.id, character: { id: c.id, name: c.name, color: c.color }, language: run.language, status: run.status, created_at: run.created_at,
      finished_at: run.finished_at, model_count: run.jobs.length, best: best ? { name: best.model.name, wer: best.metrics.wer } : null,
    };
  }

  function runView(run) {
    const base = summary(run);
    return {
      ...base, started_at: run.started_at || null, stage: run.stage || null, error: run.error || null, language_mode: run.language_mode, clips: run.clips,
      revealed: run.revealed, clone_count: db.clones.filter((c) => c.run_id === run.id).length,
      jobs: run.jobs.map(({ position, ...job }) => (job.task === 'tts' && !run.revealed ? { ...job, metrics: null, result: null } : job)),
    };
  }

  function wav(seconds) {
    const rate = 8000;
    const length = Math.round(seconds * rate);
    const b = Buffer.alloc(44 + length * 2);
    b.write('RIFF', 0); b.writeUInt32LE(36 + length * 2, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
    b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(length * 2, 40);
    for (let i = 0; i < length; i += 1) b.writeInt16LE(Math.round(6000 * Math.sin(i / 3) * Math.abs(Math.sin(i / 900))), 44 + i * 2);
    return b;
  }
  const peaks = (seconds, count) => ({ duration_s: seconds, peaks: Array.from({ length: count }, (_, i) => Math.abs(Math.sin(i / 7) * Math.cos(i / 3)) * 0.9 + 0.05) });

  class Fail extends Error {
    constructor(status, detail) {
      super(detail);
      this.status = status;
    }
  }
  const find = (list, key, what) => list.find((x) => x.id === key) || (() => { throw new Fail(404, `That ${what} no longer exists.`); })();

  async function api(method, url, body) {
    const path = url.pathname.slice(5).split('/').map(decodeURIComponent);
    const [a, b, c] = path;
    const q = url.searchParams;
    if (a === 'system') return { version: '0.1.0', accelerator: 'cpu', gpu_memory_gb: null, gpu_unused: false, memory_total_gb: 8, memory_available_gb: 6, disk_free_gb: 40, cpu_count: 4, languages: LANGUAGES, has_hf_token: false };
    if (a === 'prompts') return { language: q.get('language'), sentences: (PROMPTS[q.get('language')] || PROMPTS.en).map((x) => (db.asked++ ? `${x} ${db.asked}` : x)) };
    if (a === 'characters') {
      if (!b && method === 'GET') return db.characters.map(characterView);
      if (!b) {
        const made = { id: id(), name: body.name, color: body.color, notes: '', consent: false, created_at: now() };
        db.characters.push(made);
        return characterView(made);
      }
      const person = find(db.characters, b, 'character');
      if (method === 'PATCH') return characterView(Object.assign(person, body));
      db.characters = db.characters.filter((x) => x !== person);
      db.sets = db.sets.filter((x) => x.character_id !== b);
      db.runs = db.runs.filter((x) => x.character_id !== b);
      return null;
    }
    if (a === 'sets') {
      if (!b && method === 'GET') return db.sets.filter((s) => s.character_id === q.get('character_id')).map((s) => setView(s));
      if (!b) {
        const set = { id: id(), character_id: body.character_id, name: 'Set', language: body.language, source: body.source, created_at: now() };
        db.sets.push(set);
        return setView(set, true);
      }
      const set = find(db.sets, b, 'set');
      if (c === 'clips') {
        const position = Number(body.get('position'));
        const file = body.get('audio');
        const bytes = Buffer.from(await file.arrayBuffer());
        if (bytes.length < 100) throw new Fail(400, 'This file could not be read as audio.');
        const rate = bytes.subarray(0, 4).toString() === 'RIFF' ? bytes.readUInt32LE(28) : 32000;
        for (const [key, clip] of db.clips) if (clip.set_id === b && clip.position === position) db.clips.delete(key);
        const clip = { id: id(), set_id: b, position, transcript: body.get('transcript'), duration_s: Math.max(0.5, (bytes.length - 44) / rate), bytes };
        db.clips.set(clip.id, clip);
        return clipView(clip);
      }
      if (method === 'DELETE') {
        db.sets = db.sets.filter((x) => x !== set);
        return null;
      }
      return setView(set, true);
    }
    if (a === 'clips') {
      const clip = db.clips.get(b) || (() => { throw new Fail(404, 'That clip no longer exists.'); })();
      if (c === 'audio') return { raw: clip.bytes, type: 'audio/wav' };
      if (c === 'peaks') return peaks(clip.duration_s, Number(q.get('n') || 300));
      clip.transcript = body.transcript;
      return clipView(clip);
    }
    if (a === 'models' && b === 'refresh') {
      if (method === 'GET') return db.refreshed;
      if (db.failRefresh) throw new Fail(502, 'Could not reach Hugging Face.');
      db.refreshed = { fetched_at: now(), sort: body.sort };
      if (!models.some((m) => m.id === 'new/from-hub')) models.push(model('new/from-hub', '<img src=x onerror=alert(1)> Hub model', 'asr', { origin: 'huggingface', status: 'compatible', recommended: false }));
      return { added: 1, updated: 8, runnable: 7, fetched_at: db.refreshed.fetched_at };
    }
    if (a === 'models') {
      if (method === 'GET') return models.filter((m) => !q.get('task') || m.task === q.get('task'));
      if (method === 'POST') {
        if (!/^[\w.-]+\/[\w.-]+$/.test(body.id)) throw new Fail(400, 'Use the form owner/model-name.');
        const added = model(body.id, body.id.split('/')[1], body.task, { origin: 'huggingface', status: 'unsupported', recommended: false });
        models.push(added);
        return added;
      }
      const at = models.findIndex((m) => m.id === q.get('id'));
      if (at >= 0) models.splice(at, 1);
      return null;
    }
    if (a === 'runs') {
      if (!b && method === 'GET') return db.runs.map(summary).reverse();
      if (!b) {
        const set = find(db.sets, body.set_id, 'set');
        const person = find(db.characters, set.character_id, 'character');
        const picked = body.model_ids.map((key) => find(models, key, 'model'));
        if (picked.some((m) => m.task === 'tts') && !person.consent) throw new Fail(409, 'Voice cloning needs permission.');
        if (picked.some((m) => m.fit.state === 'wont_fit') && !body.override_fit) throw new Fail(409, 'That model will not fit.');
        if (picked.some((m) => m.restricted && !body.accepted_licenses.includes(m.id))) throw new Fail(409, 'Accept the license first.');
        const run = {
          id: id(), character_id: person.id, language: set.language, language_mode: body.language_mode, status: 'queued', created_at: now(), finished_at: null, revealed: false, startedMs: Date.now(),
          clips: setView(set, true).clips.map((x) => ({ ...x, reference: false })),
          jobs: picked.map((m, position) => ({ id: id(), position, model: { id: m.id, name: m.name, license: m.license, confidence: m.confidence, boundaries: m.boundaries }, task: m.task, status: 'queued', stage: null, progress: 0, message: null, metrics: null, result: null })),
        };
        db.runs.push(run);
        return runView(run);
      }
      const run = find(db.runs, b, 'test');
      const clones = db.clones.filter((x) => x.run_id === b);
      if (c === 'cancel') {
        advance(run);
        if (run.status === 'running' || run.status === 'queued') {
          run.status = 'cancelled';
          run.finished_at = now();
          for (const j of run.jobs) if (j.status !== 'done') j.status = 'cancelled';
        }
        return runView(run);
      }
      if (c === 'clones') {
        return {
          revealed: run.revealed, reference_clip_id: run.clips.at(-1).id, reference_audio_url: `/api/clips/${run.clips.at(-1).id}/audio`, reference_text: run.clips.at(-1).transcript, text: 'A new sentence that nobody recorded.',
          clones: clones.map((x) => ({ id: x.id, label: x.label, audio_url: `/api/clones/${x.id}/audio`, duration_s: x.duration_s, rating: x.rating, ...(run.revealed && { model: x.model, similarity: x.similarity, misheard: x.misheard, realtime_factor: x.realtime_factor }) })),
        };
      }
      if (c === 'reveal') {
        if (!clones.every((x) => x.rating.like_me && x.rating.natural && x.rating.overall)) throw new Fail(409, 'Give every voice three scores first.');
        run.revealed = true;
        return runView(run);
      }
      if (c === 'export.json') return { raw: Buffer.from(JSON.stringify(runView(run))), type: 'application/json', attach: `${b}.json` };
      if (c === 'export.pdf') return { raw: Buffer.from('%PDF-1.4\n%%EOF\n'), type: 'application/pdf', attach: `${b}.pdf` };
      if (method === 'DELETE') {
        db.runs = db.runs.filter((x) => x !== run);
        return null;
      }
      return runView(run);
    }
    if (a === 'clones') {
      const clone = find(db.clones, b, 'clone');
      if (c === 'audio' || c === 'download') return { raw: wav(clone.duration_s), type: 'audio/wav' };
      if (c === 'peaks') return peaks(clone.duration_s, Number(q.get('n') || 80));
      if (find(db.runs, clone.run_id, 'test').revealed) throw new Fail(409, 'Ratings are locked after reveal.');
      clone.rating = body;
      return body;
    }
    throw new Fail(404, 'Not found.');
  }

  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://localhost');
    const send = (status, type, data, extra = {}) => {
      res.writeHead(status, { 'Content-Type': type, 'Content-Security-Policy': CSP, 'Content-Length': Buffer.byteLength(data), ...extra });
      res.end(data);
    };
    try {
      if (!url.pathname.startsWith('/api/')) {
        const file = join(WEB, normalize(url.pathname === '/' ? '/index.html' : url.pathname));
        if (!file.startsWith(WEB)) return send(404, 'text/plain', 'Not found');
        const data = await readFile(file).catch(() => null);
        return data ? send(200, TYPES[extname(file)] || 'application/octet-stream', data) : send(404, 'text/plain', 'Not found');
      }
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      let body = Buffer.concat(chunks);
      const type = req.headers['content-type'] || '';
      if (type.startsWith('multipart/')) body = await new Response(body, { headers: { 'content-type': type } }).formData();
      else body = body.length ? JSON.parse(body) : {};
      const out = await api(req.method, url, body);
      if (out === null) {
        res.writeHead(204);
        return res.end();
      }
      if (out.raw) return send(200, out.type, out.raw, out.attach ? { 'Content-Disposition': `attachment; filename="${out.attach}"` } : {});
      return send(200, 'application/json', JSON.stringify(out));
    } catch (error) {
      if (!error.status) console.error(error);
      return send(error.status || 500, 'application/json', JSON.stringify({ detail: error.message }));
    }
  });
  return { server, db };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT || 8765);
  createMock({ jobSeconds: Number(process.env.JOB_SECONDS || 1) }).server.listen(port, '127.0.0.1', () => console.log(`mock on http://localhost:${port}`));
}
