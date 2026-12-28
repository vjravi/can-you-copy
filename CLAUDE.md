# Can You Copy

Local test bench for speech recognition and voice cloning models. One Docker container. Read `docs/TECHNICAL.md` first: it is the contract for the API, database, worker protocol and scoring.

## Commands

```bash
./start.sh                               # run at http://localhost:8000, on a GPU if there is one (--cpu to skip it)
python3 -m venv .venv && .venv/bin/pip install -e "app[dev]"
.venv/bin/pytest                         # unit and API tests, no downloads
.venv/bin/ruff check . && .venv/bin/ruff format --check .
CYC_FAKE_MODELS=1 CYC_DATA=./data .venv/bin/uvicorn cyc.main:app --reload
# Real models: needs a Python with worker/envs/main.txt installed
CYC_REAL=1 CYC_WORKER_PYTHON=<python> .venv/bin/pytest tests/real
```

## Rules

- Never invent a number. Unknown is `null` in the API and "Not available" in the UI.
- Never show aligner scores as confidence, or compare confidence between models.
- Never put details of anyone's personal machine in the repo: no hostnames, hardware models, home paths or benchmark logs that name them. Say "CPU" or "NVIDIA GPU".
- Never commit recordings, databases, model weights or tokens.
- `trust_remote_code` only for bundled models at a pinned revision.
- Start the app with `./start.sh`, and document only that. Compose alone does not look for a GPU.
- The app process never imports torch or any model library. That belongs in `worker/`.
- One worker at a time. Do not add parallel model runs.
- Keep the container usable on a CPU with 8 GB of memory.

## Style

- Python 3.12, type hints, `ruff`. Small modules, standard library first. Ask whether a dependency is needed.
- Frontend: plain ES modules and CSS, no build step, no CDN. Escape everything that came from a user, a model or Hugging Face.
- UI: light only, quiet, plenty of white space, dark teal banner. `mock/index.html` is the approved design.
- UI text: plain words, sentence case, short.
- German is as important as English. Test umlauts, ß and compound words.

## Adding a model

1. Same architecture as an existing adapter: add an entry to `app/cyc/data/catalog.json` with a pinned revision.
2. New family: add `worker/cyc_worker/adapters/<name>.py`, register it, add a rule to `ADAPTER_RULES`, and add an env file only if its versions conflict with an existing one.
3. Run it for real once before setting `"status": "tested"`.
