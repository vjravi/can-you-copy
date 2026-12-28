"""The model list: bundled catalog, Hugging Face refresh, fit and recommendations."""

import hashlib
import json
import re
from pathlib import Path

import httpx

from cyc import system
from cyc.config import LANGUAGES, Settings
from cyc.db import Database, now

CATALOG = Path(__file__).parent / "data" / "catalog.json"
HF_API = "https://huggingface.co/api/models"
TASK_TAGS = {"asr": "automatic-speech-recognition", "tts": "text-to-speech"}
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")

# architecture in config.json -> adapter
ADAPTER_RULES = {
    "WhisperForConditionalGeneration": "whisper",
    "CohereAsrV2ForConditionalGeneration": "cohere_v2",
    "ParakeetForTDT": "parakeet_tdt",
    "Qwen3ASRForConditionalGeneration": "qwen3_asr",
    "Qwen3TTSForConditionalGeneration": "qwen_tts",
}

# adapter -> (task, environment, confidence, boundaries)
ADAPTERS = {
    "whisper": ("asr", "main", "derived", "native"),
    "cohere_v2": ("asr", "main", "derived", "native"),
    "parakeet_tdt": ("asr", "main", "derived", "native"),
    "qwen3_asr": ("asr", "main", "derived", "aligner"),
    "qwen_tts": ("tts", "qwen_tts", "none", "aligner"),
    "voxcpm": ("tts", "voxcpm", "none", "aligner"),
    "chatterbox": ("tts", "chatterbox", "none", "aligner"),
    "ming": ("tts", "ming", "none", "aligner"),
}

PERMISSIVE_LICENSES = {
    "apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "bsd-2-clause", "bsd-3-clause",
}  # fmt: skip
_LICENSE_NAMES = {
    name.lower(): name
    for name in (
        "Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0",
        "CC-BY-NC-ND-4.0", "CC0-1.0", "BSD-2-Clause", "BSD-3-Clause", "GPL-3.0", "LGPL-3.0",
        "AGPL-3.0",
    )
}  # fmt: skip
_OTHER_RUNTIMES = {"gguf", "mlx", "coreml", "onnx", "ctranslate2", "transformers.js"}
_OTHER_RUNTIME_NAME = re.compile(
    r"(^|[-_.])(gguf|mlx|onnx|coreml|ct2|ctranslate2)($|[-_.])", re.IGNORECASE
)
_EXPAND = (
    "cardData", "config", "downloads", "gated", "library_name", "likes", "safetensors", "sha",
    "siblings", "tags",
)  # fmt: skip
# The starting selection on a CPU stays modest.
CPU_ASR_PICKS = 3
CPU_DOWNLOAD_GB = 8.5
UNCHANGED = "The model list was not changed."
_DTYPE_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "F16": 2, "BF16": 2, "I16": 2}


class HubError(Exception):
    """Hugging Face could not be read."""


def license_name(license_id: str | None) -> str | None:
    """The usual spelling of a Hugging Face license id; unknown ids stay as they are."""
    return _LICENSE_NAMES.get(license_id, license_id)


def valid_repo_id(repo_id: str) -> bool:
    return bool(REPO_ID.fullmatch(repo_id)) and ".." not in repo_id


def http_client(token: str | None) -> httpx.Client:
    headers = {"User-Agent": "can-you-copy"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(headers=headers, timeout=30, follow_redirects=True)


def bundled() -> list[dict]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))["models"]


def _save(con, model: dict) -> None:
    con.execute(
        "INSERT INTO models (id, task, data, origin, updated_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET task = excluded.task, data = excluded.data, "
        "origin = excluded.origin, updated_at = excluded.updated_at",
        (model["id"], model["task"], json.dumps(model), model["origin"], now()),
    )


def sync_bundled(db: Database) -> None:
    """Write bundled entries to the database, keeping refreshed download and like counts."""
    entries = bundled()
    ids = [m["id"] for m in entries]
    with db.connect() as con:
        old = {r["id"]: json.loads(r["data"]) for r in con.execute("SELECT id, data FROM models")}
        marks = ",".join("?" * len(ids))
        con.execute(
            f"DELETE FROM models WHERE origin = 'bundled' AND id NOT IN ({marks})",
            ids,
        )
        for model in entries:
            for key in ("downloads", "likes"):
                if old.get(model["id"], {}).get(key) is not None:
                    model[key] = old[model["id"]][key]
            _save(con, model)


def load(db: Database) -> list[dict]:
    """All stored models, bundled ones first in catalog order."""
    with db.connect() as con:
        rows = con.execute("SELECT data FROM models ORDER BY rowid").fetchall()
    return sorted((json.loads(r["data"]) for r in rows), key=lambda m: m["origin"] != "bundled")


def _find_any_case(con, model_id: str) -> dict | None:
    """Hugging Face ids ignore capitals, so a different spelling is the same model."""
    row = con.execute("SELECT data FROM models WHERE id = ? COLLATE NOCASE", (model_id,)).fetchone()
    return json.loads(row["data"]) if row else None


def get(db: Database, model_id: str) -> dict | None:
    with db.connect() as con:
        row = con.execute("SELECT data FROM models WHERE id = ?", (model_id,)).fetchone()
    return json.loads(row["data"]) if row else None


# --- Hugging Face metadata ---------------------------------------------------


def _fetch(client: httpx.Client, url: str, params: list[tuple[str, str]]):
    try:
        response = client.get(url, params=params)
        if response.status_code == 404 or response.status_code == 401:
            return None
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HubError(
            "Hugging Face could not be reached. The model list was not changed."
        ) from exc


def _is_conversion(info: dict) -> bool:
    library = (info.get("library_name") or "").lower()
    if library in _OTHER_RUNTIMES or _OTHER_RUNTIME_NAME.search(info["id"].split("/")[1]):
        return True
    return library != "transformers" and bool({"mlx", "ctranslate2"} & set(info.get("tags") or []))


def _has_safetensors(info: dict) -> bool:
    return any(s.get("rfilename", "").endswith(".safetensors") for s in info.get("siblings") or [])


def _memory(params: int | None, stored: dict | None = None) -> dict:
    """Weights at the loaded precision plus room to work. An estimate.

    `stored` is the number of parameters per precision in the files. Converting to another
    precision needs room for the stored copy too.
    """
    if not params:
        return {"memory_gb": None, "memory_cpu_gb": None, "memory_cpu16_gb": None}
    stored = stored or {"F32": params}
    half = sum(n for kind, n in stored.items() if kind in ("F16", "BF16"))
    full = stored.get("F32", 0)
    return {
        "memory_gb": round(params * 2 / system.GB + 1, 1),
        "memory_cpu_gb": round((params * 4 + half * 2) / system.GB + 1, 1),
        "memory_cpu16_gb": round(
            (params * 2 + full * 4 + stored.get("F16", 0) * 2) / system.GB + 1, 1
        ),
    }


def from_hub(info: dict, task: str) -> dict:
    """Turn Hugging Face model metadata into a Model. Metadata is untrusted."""
    repo_id = info["id"]
    config = info.get("config") or {}
    card = info.get("cardData") or {}
    adapter = None
    for architecture in config.get("architectures") or []:
        candidate = ADAPTER_RULES.get(architecture)
        if candidate and ADAPTERS[candidate][0] == task:
            adapter = candidate
    # Only Base checkpoints of Qwen3-TTS can clone a voice.
    if adapter == "qwen_tts" and not repo_id.lower().endswith("-base"):
        adapter = None
    # The original Qwen3-ASR layout does not load in Transformers; native ones add this file.
    names = {s.get("rfilename") for s in info.get("siblings") or []}
    if adapter == "qwen3_asr" and "processor_config.json" not in names:
        adapter = None
    if not _has_safetensors(info) or _is_conversion(info):
        adapter = None
    _, env, confidence, boundaries = ADAPTERS.get(adapter, (None, None, "none", "aligner"))

    tensors = info.get("safetensors") or {}
    params = tensors.get("total")
    size = sum(n * _DTYPE_BYTES.get(d, 1) for d, n in (tensors.get("parameters") or {}).items())
    languages = card.get("language")
    languages = [languages] if isinstance(languages, str) else languages
    if isinstance(languages, list):
        languages = [c for c in languages if isinstance(c, str) and 2 <= len(c) <= 3] or None
    else:
        languages = None
    license_name = card.get("license")
    license_name = license_name if isinstance(license_name, str) else None
    return {
        "id": repo_id,
        "name": repo_id.split("/")[1],
        "task": task,
        "summary": "Added from Hugging Face. Not tested with this app.",
        "adapter": adapter,
        "env": env,
        "status": "compatible" if adapter else "unsupported",
        "origin": "huggingface",
        "languages": languages,
        "params": params,
        "download_gb": round(size / system.GB, 2) if size else None,
        **_memory(params, (info.get("safetensors") or {}).get("parameters")),
        "license": license_name,
        "restricted": license_name not in PERMISSIVE_LICENSES,
        "gated": bool(info.get("gated")),
        "downloads": info.get("downloads"),
        "likes": info.get("likes"),
        "revision": info.get("sha"),
        "confidence": confidence,
        "boundaries": boundaries,
        "evidence": None,
        # Weights and tokenizer files only; never repository code.
        "files": ["*.json", "*.jinja", "*.txt", "*.safetensors", "*.model"],
    }


def _expand() -> list[tuple[str, str]]:
    return [("expand[]", name) for name in _EXPAND]


def _valid_info(info: object) -> bool:
    return isinstance(info, dict) and valid_repo_id(str(info.get("id", "")))


def refresh(db: Database, client: httpx.Client, sort: str, limit: int) -> dict:
    """Read the top models of both tasks. Nothing changes unless both reads succeed."""
    key = "trendingScore" if sort == "trending" else sort
    found = []
    for task, tag in TASK_TAGS.items():
        query = [("pipeline_tag", tag), ("sort", key), ("limit", str(limit)), *_expand()]
        listing = _fetch(client, HF_API, query)
        if not isinstance(listing, list):
            raise HubError(
                "Hugging Face sent an unexpected answer. The model list was not changed."
            )
        for info in listing:
            if not _valid_info(info) or not _has_safetensors(info) or _is_conversion(info):
                continue
            found.append(from_hub(info, task))

    added = updated = runnable = 0
    with db.connect() as con:
        for model in found:
            old = _find_any_case(con, model["id"])
            if old is None:
                added += 1
            else:
                updated += 1
                if old["origin"] == "bundled":
                    old["downloads"], old["likes"] = model["downloads"], model["likes"]
                    model = old
                else:
                    model["id"] = old["id"]
            runnable += model["status"] != "unsupported"
            _save(con, model)
    fetched_at = now()
    db.set_setting("refresh", json.dumps({"fetched_at": fetched_at, "sort": sort}))
    return {"added": added, "updated": updated, "runnable": runnable, "fetched_at": fetched_at}


def add(db: Database, client: httpx.Client, repo_id: str, task: str) -> dict | None:
    """Add one repository by id. Returns None if Hugging Face has no such model."""
    existing = get(db, repo_id)
    if existing:
        return existing
    info = _fetch(client, f"{HF_API}/{repo_id}", _expand())
    if not _valid_info(info):
        return None
    with db.connect() as con:
        # The Hub answers with its own spelling, which may be one we already have.
        existing = _find_any_case(con, info["id"])
        if existing:
            return existing
        model = from_hub(info, task)
        _save(con, model)
    return model


# --- What fits this machine --------------------------------------------------


def is_downloaded(settings: Settings, model: dict) -> bool:
    """True once the worker has marked this snapshot, with these files, as complete."""
    if settings.fake_models or not model.get("revision"):
        return False
    # Must match the marker written by cyc_worker.download.
    key = json.dumps([model["id"], model["revision"], model.get("files") or None])
    name = hashlib.sha256(key.encode()).hexdigest()[:16]
    return (settings.data_dir / "hf" / "hub" / "cyc-complete" / name).is_file()


# Leave room for the app, the system and the display.
USABLE = 0.9


def fit(model: dict, accel: str, capacity_gb: float | None) -> dict:
    need = model.get("memory_gb")
    where = "GPU memory" if accel == "cuda" else "memory"
    if model["status"] == "unsupported":
        return {"state": "unknown", "reason": "No adapter can run this model yet."}
    if need is None or capacity_gb is None:
        return {"state": "unknown", "reason": "How much memory it needs is not known."}
    if need > capacity_gb * USABLE:
        reason = (
            f"Needs about {need:g} GB of {where}. There is {capacity_gb:g} GB in total, "
            "and some of it is kept free for the system."
        )
        return {"state": "wont_fit", "reason": reason}
    if accel == "cpu" and (model["task"] == "tts" or (model.get("params") or 0) > 1e9):
        return {"state": "slow", "reason": "Runs on a CPU, but expect a long wait."}
    return {"state": "fits", "reason": f"Needs about {need:g} GB of {where}."}


def for_device(model: dict, accel: str, capacity_gb: float | None) -> dict:
    """GPUs load 16-bit weights and CPUs 32-bit, so the memory estimate differs.

    Recognition workers fall back to 16-bit on a CPU when 32-bit does not fit.
    """
    cpu = model.get("memory_cpu_gb")
    if accel != "cpu" or not cpu:
        return model
    reduced = model["task"] == "asr" and capacity_gb and cpu > capacity_gb * USABLE
    if reduced:  # reading 32-bit files into 16-bit can take more than the weights alone
        return {**model, "memory_gb": model.get("memory_cpu16_gb") or model["memory_gb"]}
    return {**model, "memory_gb": cpu}


def available(settings: Settings, model: dict) -> bool:
    """Whether this version of the worker has the adapter and environment the model needs."""
    worker = settings.worker_dir
    return bool(model["adapter"] and model["env"]) and (
        (worker / "cyc_worker" / "adapters" / f"{model['adapter']}.py").is_file()
        and (worker / "envs" / f"{model['env']}.txt").is_file()
    )


def capacity_gb(settings: Settings) -> float | None:
    if settings.accel == "cuda":
        return system.gpu_memory_gb(settings.accel)
    return system.memory_gb()[0]


def _supports(model: dict, language: str | None) -> bool:
    return not language or model["languages"] is None or language in model["languages"]


def _candidates(models: list[dict], task: str, language: str | None) -> list[dict]:
    found = [
        m
        for m in models
        if m["task"] == task
        and m["status"] != "unsupported"
        and m["origin"] == "bundled"
        and not m["restricted"]
        and not m["gated"]
        and m["fit"]["state"] in ("fits", "slow")
        and _supports(m, language)
        # A language-specific model is not a good default without a chosen language.
        and (language or m["languages"] is None or len(m["languages"]) > 1)
    ]
    # Lowest published error rate first; catalog order otherwise.
    found.sort(key=lambda m: (m["evidence"] or {}).get("wer", float("inf")))
    return found


def _spread(candidates: list[dict], count: int) -> list[dict]:
    """The best of each model family first, then the next best."""
    first_of_family: dict[str, dict] = {}
    for m in candidates:
        first_of_family.setdefault(m["adapter"], m)
    picks = list(first_of_family.values())[:count]
    return picks + [m for m in candidates if m not in picks][: count - len(picks)]


def _size(model: dict) -> float:
    return float("inf") if model["download_gb"] is None else model["download_gb"]


def recommend(models: list[dict], language: str | None, accel: str) -> set[str]:
    """A starting selection: generous on a GPU, light on a CPU."""
    asr, tts = (_candidates(models, task, language) for task in ("asr", "tts"))
    if accel == "cuda":
        return {m["id"] for m in _spread(asr, 5) + _spread(tts, 3)}

    # One cloning model: the lightest that runs well, or the lightest at all.
    quick = [m for m in tts if m["fit"]["state"] == "fits"]
    picks = sorted(quick or tts, key=lambda m: m["memory_gb"] or float("inf"))[:1]
    total = sum(_size(m) for m in picks)
    families: set[str] = set()
    for m in asr:
        if (
            len(families) < CPU_ASR_PICKS
            and m["fit"]["state"] == "fits"
            and m["adapter"] not in families
            and total + _size(m) <= CPU_DOWNLOAD_GB
        ):
            families.add(m["adapter"])
            picks.append(m)
            total += _size(m)
    return {m["id"] for m in picks}


def present(settings: Settings, models: list[dict], language: str | None = None) -> list[dict]:
    """Add the fields that depend on this machine and drop internal ones."""
    capacity = capacity_gb(settings)
    out = []
    for model in models:
        model = dict(for_device(model, settings.accel, capacity))
        model.pop("memory_cpu_gb", None)
        model.pop("memory_cpu16_gb", None)
        if not available(settings, model):
            model["status"] = "unsupported"
        model["fit"] = fit(model, settings.accel, capacity)
        model["downloaded"] = is_downloaded(settings, model)
        out.append(model)
    chosen = recommend(out, language, settings.accel)
    for model in out:
        model["recommended"] = model["id"] in chosen
        model.pop("files", None)
        model["license"] = license_name(model["license"])
        if model["evidence"]:
            model["evidence"] = {k: model["evidence"][k] for k in ("text", "url", "date")}
    return out


def filter_models(models: list[dict], task: str | None, language: str | None) -> list[dict]:
    if language not in LANGUAGES:
        language = None
    return [m for m in models if (not task or m["task"] == task) and _supports(m, language)]
