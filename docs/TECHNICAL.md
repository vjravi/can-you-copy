# Can You Copy: technical design

Can You Copy is a local test bench for speech models. You record or upload a few sentences, run them through speech recognition and voice cloning models from Hugging Face, and compare what each model heard, how confident it was, and how well it can sound like you.

This document is the contract between the parts of the system. If code and this document disagree, fix one of them in the same change.

## Goals

- `./start.sh` is the whole installation and the only documented way to start. If a test container can see an NVIDIA GPU, it copies `compose.gpu.yaml` to `compose.override.yaml` (not in git) and Compose reads that. Compose cannot decide this itself: asking for a GPU that is not there is an error, so on a fresh clone it would run on the CPU without looking. `./start.sh --cpu` removes the copy. `CYC_ACCEL` is `auto`, `cpu` or `cuda`; `auto` uses the GPU if the container has one. `gpu_unused` in `/api/system` is true when the host has an NVIDIA driver but the app was started for the CPU. One container, no accounts, no cloud services.
- Useful on a CPU with 8 GB of memory. An NVIDIA GPU is optional.
- Honest numbers: never invent a score, always say where one came from.
- Adding a model family means adding one adapter, not touching the app.

Not goals: training, streaming benchmarks, multi-user hosting, public leaderboards.

## Architecture

```
Browser (static HTML, CSS, ES modules)
   |  HTTP, same origin
FastAPI app  ---- SQLite (/data/app.db)
   |  one job at a time
Runner ---- starts a subprocess per model ----> Worker (python -m cyc_worker)
   |                                              runs in an isolated environment
   +-- scoring, exports                           /data/envs/<env>
```

### Why one container with several Python environments

Model libraries pin versions that conflict (for example `qwen-tts` needs Transformers 4 while Cohere Transcribe needs Transformers 5). The image contains only the app, `uv` and `ffmpeg`. Each **environment** is a requirements file in `worker/envs/`; `uv` installs it into `/data/envs/<name>` the first time a model needs it. The image stays small and people only download what they use.

Each model runs in its own process. When the process exits, all its memory is returned, which is what makes small machines workable. Only one worker runs at a time.

### Layout

| Path | Contents |
|---|---|
| `app/cyc/` | FastAPI app: `main.py`, `api/`, `db.py`, `runner.py`, `scoring.py`, `catalog.py`, `system.py`, `export/` |
| `app/cyc/data/catalog.json` | Bundled model list, works offline |
| `sentences/<lang>.txt`, `sentences/clones/<lang>.txt` | Sentences to read aloud, and for clones to say. One per line, `#` for comments. Mounted into the container and read on every request |
| `worker/cyc_worker/` | Worker entry point and `adapters/` |
| `worker/envs/<name>.txt` | Pinned requirements per environment |
| `web/` | Frontend, no build step |
| `docs/index.html`, `docs/assets/` | Project page, served by GitHub Pages from `docs/` on `main` |
| `tests/` | `unit/`, `api/`, `worker/`, `e2e/` |
| `/data` (volume) | `app.db`, `audio/`, `hf/` (model cache), `envs/`, `runs/` |

## Concepts

- **Character**: a voice you test with, such as yourself or a persona you play. Has a name, a color and a consent flag. Cloning is refused unless consent is set.
- **Set**: an ordered group of 1 to 10 clips by one character in one language. Each clip has audio and the transcript of what was actually said.
- **Run**: one set tested against a chosen list of models. A run keeps a snapshot of transcripts, so later edits never change old results.
- **Job**: one model within a run.
- **Clone**: audio produced by one cloning job, plus your rating.

## Database

SQLite in WAL mode with foreign keys on. Migrations are numbered SQL files in `app/cyc/migrations/`, applied at startup and tracked with `PRAGMA user_version`. IDs are random 12 character strings. Times are UTC ISO 8601.

| Table | Columns |
|---|---|
| `characters` | id, name, color, notes, consent, created_at |
| `sets` | id, character_id, name, language, source (`record`/`upload`), created_at |
| `clips` | id, set_id, position, transcript, path, path_16k, duration_s, sample_rate, created_at |
| `models` | id (Hugging Face repo id), task, data (JSON, the Model object), origin, updated_at |
| `runs` | id, set_id, character_id, language, language_mode, status, error, snapshot (JSON: clips and transcripts), system (JSON), revealed, created_at, started_at, finished_at |
| `jobs` | id, run_id, model_id, task, position, status, stage, progress, message, model (JSON snapshot), metrics (JSON), result (JSON), started_at, finished_at |
| `clones` | id, job_id, run_id, label, path, text, duration_s, similarity, misheard, like_me, natural, overall, notes |
| `settings` | key, value |

Runs keep their own copy of the clip audio. Deleting a set deletes its runs; deleting a character deletes its sets, clips, runs, clones and files.

Run and job statuses: `queued`, `running`, `done`, `failed`, `cancelled`. A run is `done` if at least one job finished. Jobs left `running` by a restart become `failed` with a message; queued ones resume.

## HTTP API

JSON under `/api`. Errors are `{"detail": "Sentence a person can act on."}` with a fitting status code.

**System**
- `GET /api/system` -> `{version, accelerator: "cpu"|"cuda", gpu_memory_gb: number|null, gpu_unused: bool, memory_total_gb, memory_available_gb, disk_free_gb, cpu_count, languages: [{code, name}], has_hf_token}`. Returns 503 if the runner has stopped; the container healthcheck uses it.

**Characters**
- `GET /api/characters` -> `[Character]`, `POST /api/characters`, `PATCH /api/characters/{id}`, `DELETE /api/characters/{id}`
- Character: `{id, name, color, notes, consent, created_at, set_count, run_count}`

**Prompts, sets and clips**
- `GET /api/prompts?language=de&character_id=&shown=` -> `{language, sentences: [string]}`: five at random, those the character has recorded least often first. `shown` can repeat, and counts as recorded, so new sentences differ from those on screen. The page keeps them until the recording is used in a test or the user asks for new ones.
- `GET /api/sets?character_id=` -> `[Set]` (without clips), `POST /api/sets` `{character_id, language, source, name?}`, `GET /api/sets/{id}` (with clips), `DELETE /api/sets/{id}`
- Set: `{id, character_id, name, language, source, created_at, clip_count, duration_s, clips?: [Clip]}`
- `POST /api/sets/{id}/clips` multipart `audio`, `transcript`, `position` -> Clip. Posting to a position that exists replaces it.
- Clip: `{id, position, transcript, duration_s, audio_url}`. Positions start at 0. Replacing a clip gives it a new id.
- `PATCH /api/clips/{id}` `{transcript}`, `DELETE /api/clips/{id}`, `GET /api/clips/{id}/audio`, `GET /api/clips/{id}/peaks?n=300` -> `{duration_s, peaks: [0..1]}`

**Models**
- `GET /api/models?task=&language=` -> `[Model]`
- `POST /api/models/refresh` `{sort: "trending"|"downloads"|"likes", limit: 1..50}` -> `{added, updated, runnable, fetched_at}`
- `GET /api/models/refresh` -> `{fetched_at, sort}` or nulls
- `POST /api/models` `{id, task}` adds any repo id; `DELETE /api/models?id=` removes a non-bundled one
- Model: `{id, name, task: "asr"|"tts", summary, adapter: string|null, env: string|null, status: "tested"|"compatible"|"unsupported", origin: "bundled"|"huggingface", languages: [code]|null, params, download_gb, memory_gb, license, restricted, gated, downloads, likes, revision, confidence: "word"|"derived"|"none"|"todo", boundaries: "native"|"aligner", evidence: {text, url, date}|null, downloaded, recommended, fit: {state: "fits"|"slow"|"wont_fit"|"unknown", reason}}`

**Runs**
- `POST /api/runs` `{set_id, model_ids, language_mode: "set"|"detect", accepted_licenses: [model id], override_fit: bool}` -> Run. 409 if a cloning model is chosen without consent, or a restricted license is not accepted, or a model will not fit and `override_fit` is false.
- `GET /api/runs?character_id=` -> `[RunSummary]`, `GET /api/runs/{id}` -> Run, `DELETE /api/runs/{id}`, `POST /api/runs/{id}/cancel`
- RunSummary: `{id, character: {id, name, color}, language, status, created_at, finished_at, model_count, best: {name, wer}|null}`
- Run: `RunSummary` plus `{language_mode, started_at, error, stage: "aligning"|"comparing_voices"|null, clips: [Clip + reference (transcript text)], jobs: [Job], revealed, clone_count}`. `stage` covers the work after the last job. `clone_count` stays 0 until the run finishes, so arrival order cannot reveal a model.
- Job: `{id, model: {id, name, license, confidence, boundaries}, task, status, stage, progress, message, metrics, result}`. For cloning jobs, `metrics` and `result` stay null until reveal.
- The UI polls `GET /api/runs/{id}` once a second while a run is active.

**Clones**
- `GET /api/runs/{id}/clones` -> `{revealed, reference_clip_id, reference_audio_url, reference_text, text, clones: [{id, label, audio_url, duration_s, rating: {like_me, natural, overall, notes}, model?, similarity?, misheard?, realtime_factor?}]}`. Optional fields appear only after reveal; `model` has the shape of `Job.model`. `reference_clip_id` is the held-out clip. Labels are "Voice A" and so on, in random order.
- `PUT /api/clones/{id}/rating` `{like_me, natural, overall: 1..5|null, notes}`; 409 after reveal
- `POST /api/runs/{id}/reveal`; 409 until every clone has three scores
- `GET /api/clones/{id}/download` is the clone as a file: the neutral copy named after its label before the reveal, the model's original audio named after the model afterwards
- `GET /api/clones/{id}/audio`, `GET /api/clones/{id}/peaks?n=`, `GET /api/runs/{id}/reference/audio`
- To keep the rating blind, clones and the reference are served as copies with the same format and loudness, no metadata and no file times. Similarity uses the original files.

**Exports**
- `GET /api/runs/{id}/export.json` and `GET /api/runs/{id}/export.pdf`. Neither contains audio. System information is limited to accelerator type and memory. Clone model names appear only after reveal.

### ASR job result

```json
{"clips": [{
  "clip_id": "...", "text": "raw text", "language": "de", "inference_s": 0.7,
  "wer": 0.1, "cer": 0.02, "errors": {"sub": 1, "del": 0, "ins": 0}, "ref_words": 10,
  "words": [{"text": "gilt", "norm": "gilt", "confidence": 0.93, "tokens": [{"text": " gilt", "logprob": -0.07}],
             "native": {"start": 1.2, "end": 1.5}, "aligned": {"start": 1.21, "end": 1.52}, "op": "ok", "ref": "gilt"}],
  "missed": [{"ref": "erst", "ref_index": 4, "after_word": 3}]
}]}
```

`metrics`: `{wer, wer_low, wer_high, cer, errors: {sub, del, ins, total}, ref_words, load_s, inference_s, audio_s, realtime_factor, peak_memory_gb, precision, device, mean_confidence, language_correct}`. Anything unknown is `null`, never `0`. `native.end` can be `null` on its own when a model gives only a start. `missed[].after_word` is -1 before the first word.

## Worker protocol

The runner starts `/data/envs/<env>/bin/python -m cyc_worker --request <file>` with `HF_HOME=/data/hf`. On a GPU the folder is `<env>-cuda`, so both versions can stay installed.

Request:
```json
{"task": "asr"|"tts"|"align"|"similarity", "adapter": "whisper", "model": {"id": "...", "revision": "...", "files": ["*.json", "model.safetensors"]},
 "device": "cpu", "threads": 4, "language": "de" | null, "out_dir": "...",
 "clips": [{"id": "...", "wav": "...", "wav_16k": "...", "transcript": "..."}],
 "synth": [{"id": "...", "text": "..."}], "pairs": [{"id": "...", "a": "...", "b": "..."}],
 "texts": [{"id": "...", "clip_id": "...", "words": ["..."]}]}
```

- `model.files` is an optional list of file name patterns. Only matching files are downloaded, because some repos hold far more than we load. Second copies of the same weights (full precision, consolidated or older formats) are skipped.
- Progress goes to stdout, one JSON object per line: `{"event": "stage", "stage": "downloading"|"loading"|"running", "progress": 0.0, "message": "..."}`. Lines that are not JSON are logs. While software installs, `progress` is the network data received divided by the sizes uv announced, or null while that is not known. The page shows no percentage for `loading`, which cannot be measured.
- The last event is `{"event": "result", "path": "<out_dir>/result.json"}` or `{"event": "error", "kind": "memory"|"download"|"access"|"unsupported"|"crash", "message": "..."}`.
- Result files: `asr` -> `{load_s, peak_memory_gb, precision, clips: [{clip_id, text, language, inference_s, words: [{text, start, end, confidence, tokens}]}]}`; `tts` -> `{load_s, peak_memory_gb, outputs: [{id, path, inference_s, duration_s}]}`; `align` -> `{texts: [{id, words: [{start, end} | null]}]}`; `similarity` -> `{pairs: [{id, score}]}`.
- `load_s` leaves out the download. `precision` is `32-bit`, `16-bit` or `null`.
- The worker never computes WER and never touches the database.

An adapter subclasses `AsrAdapter` or `TtsAdapter`, declares `name`, and is registered in `adapters/__init__.py` with a lazy import, so one environment never imports another's libraries.

### Environments and adapters

| Env | Adapters | Models |
|---|---|---|
| `main` | `whisper`, `cohere_v2`, `parakeet_tdt`, `qwen3_asr`, `align`, `similarity` | All speech recognition, shared aligner (Cohere Transcribe 2.0 Nano), speaker similarity |
| `qwen_tts` | `qwen_tts` | Qwen3-TTS Base |
| `voxcpm` | `voxcpm` | VoxCPM2 |
| `chatterbox` | `chatterbox` | Chatterbox Multilingual V3 |
| `ming` | `ming` | Ming-3.0-tts 0.5B, whose code is fetched from its repository at a pinned commit |

The `fake` adapter returns deterministic output with the standard library only. It exists for tests and is available when `CYC_FAKE_MODELS=1`.

## Scoring

- **Normalization** per language: Unicode NFKC, lower case, punctuation removed, whitespace collapsed; apostrophes and hyphens inside words are kept. German keeps umlauts and ß. Numbers are not rewritten in this version; the UI shows raw text too.
- **WER** is word edit distance over reference words, pooled over all clips. **CER** is the same on characters.
- **Range**: 95% bootstrap over clips when there are at least 5 clips with differing error rates, otherwise a Wilson interval on errors, so a perfect score still gets a range. The range is null when there are more errors than reference words. Five sentences is a small sample and the UI says so.
- **Confidence**: `word` if the model gives a score per word; `derived` is `exp(mean token logprob)` for the word's tokens; `none` if the model exposes nothing; `todo` if our adapter does not read it yet. Never comparable between models.
- **Boundaries**: `native` from the model (Whisper gives no end for a word before a pause or at the end of a clip, so that end is unknown), `aligned` from the shared aligner. Aligner scores are never shown as confidence.
- **Speaker similarity**: cosine similarity of speaker embeddings between the held-out real clip and the clone, using WeSpeaker ResNet34-LM.
- **Misheard**: word errors when a recognition model listens to the clone. A model that writes "9" for "nine" counts as an error, here and in WER.
- **Cloning protocol**: every clone says the same new sentence, picked at random from `sentences/clones`: never one of the recorded sentences, and not one from an earlier test of the character while others are left. It is saved in the run's snapshot. The last clip is held out as the recording to compare with. The best earlier clip (3 to 15 seconds) is the reference. With one clip, that clip serves both purposes and the UI says so.

## Working within limited resources

- `memory_gb` is measured for tested models on a CPU, at the precision they ran in, and estimated from parameter counts otherwise. Converting weights to another precision needs room for both copies, so the stored precision counts. Recognition workers switch to 16-bit weights when 32-bit ones would not fit, and `fit` then uses the 16-bit figure. The precision used is saved with each result. `peak_memory_gb` in results is process memory, so on a GPU it does not include GPU memory. `fit` compares it with memory the container can use (cgroup limit, or GPU memory).
- `recommended` on a CPU is up to 3 recognition models from different families plus the lightest cloning model, about 8 GB of models in total. On a GPU it is up to 5 and 3 that fit. Larger models stay selectable.
- `wont_fit` blocks starting a job unless the user overrides; an out of memory exit becomes a clear message and the run continues.
- A stopped download cannot be resumed, so its partial files are deleted.
- Before a run, free disk space is checked against the models and environments still to be downloaded.

## Refreshing the model list

`POST /api/models/refresh` reads public Hugging Face metadata for `automatic-speech-recognition` and `text-to-speech`. No audio or usage data is sent. For each repo:

1. Skip repos without safetensors weights, and conversions for other runtimes (GGUF, MLX, Core ML, ONNX, CTranslate2).
2. Match `config.architectures` to an adapter in `ADAPTER_RULES`. A match is `compatible`; no match is `unsupported`, shown but not selectable.
3. Never enable `trust_remote_code` for a refreshed model. Only bundled entries at a pinned revision may use it.
4. Bundled entries keep their curated fields and pinned revision; only download counts and likes are updated.

The refresh fails safely: with no network, the existing list stays.

## Security and privacy

- Published on `127.0.0.1` only. Requests with an unexpected `Host` or cross-site `Origin` are refused, which stops DNS rebinding and drive-by requests.
- Recordings stay in `/data`. The only outbound traffic is to Hugging Face and package indexes, and, for Ming and Chatterbox, their code repositories at pinned commits. Fonts are bundled. Usage reporting in Hugging Face Hub and ONNX Runtime is switched off.
- Uploads: at most 50 MB and 60 seconds per clip, decoded by `ffmpeg` with a time limit and no network protocols. File names from the browser are never used as paths.
- The container runs as an unprivileged user. Weights load from safetensors where possible; other formats only for bundled models at pinned revisions.
- `HF_TOKEN` is optional, is never logged and never returned by the API. Only workers receive it, not package installs. Install scripts still run as the same user, so use a read-only token.

## Testing

| Level | What | Needs |
|---|---|---|
| `tests/unit` | scoring, normalization, catalog rules, migrations, exports | nothing |
| `tests/api` | the API with the fake adapter | ffmpeg |
| `tests/e2e` | browser flow with the fake adapter | Chromium |
| `tests/real` | real small models, opt in with `CYC_REAL=1` | network, several GB, and `CYC_WORKER_PYTHON` pointing at a Python with `worker/envs/main.txt` installed |
