"""Runs queued tests, one model at a time, each in its own process."""

import json
import logging
import shutil
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from cyc import audio, catalog, envs, process, scoring
from cyc.config import Settings
from cyc.db import Database, new_id, now

log = logging.getLogger(__name__)

ALIGN_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
IDLE_TIMEOUT_S = 30 * 60  # long enough for one slow clip on a CPU
REFERENCE_COPY = "reference.play.wav"
# Settings a worker may inherit besides the basics. HF_TOKEN is added separately.
WORKER_SETTINGS = (
    "HF_ENDPOINT", "HF_HUB_OFFLINE", "HF_HUB_DOWNLOAD_TIMEOUT", "HF_HUB_DISABLE_XET",
)  # fmt: skip
NO_CONSENT = "Permission to clone this voice was withdrawn, so no clone was made."
OUT_OF_MEMORY = "This model ran out of memory. Try a smaller model or close other programs."


class JobError(Exception):
    """A message a person can act on."""


def pick_reference(clips: list[dict]) -> dict:
    """The voice sample for cloning: the longest earlier clip of 3 to 15 seconds.

    The last clip is held out, to compare the clones with a recording no model has heard.
    With a single clip it serves both purposes.
    """
    earlier = clips[:-1] or clips
    good = [c for c in earlier if 3 <= c["duration_s"] <= 15]
    if good:
        return max(good, key=lambda c: c["duration_s"])
    return min(earlier, key=lambda c: max(3 - c["duration_s"], c["duration_s"] - 15))


def clone_text(snapshot: dict) -> str:
    """What every clone says. Older tests used the last recorded sentence."""
    return snapshot.get("clone_text") or snapshot["clips"][-1]["transcript"]


def play_path(original: Path) -> Path:
    return original.with_suffix(".play.wav")


def _sum(values: list) -> float | None:
    return None if any(v is None for v in values) else round(sum(values), 3)


def _ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b, 3) if a is not None and b else None


class Runner:
    def __init__(self, settings: Settings, db: Database):
        self.settings = settings
        self.db = db
        self.lock = threading.Lock()
        self.current: str | None = None
        self._cancelled: set[str] = set()
        self._broken: set[str] = set()  # runs still to be marked as failed
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- control -------------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self.recover()
        self._thread = threading.Thread(target=self._loop, name="runner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wake(self) -> None:
        self._wake.set()

    def recover(self) -> None:
        """After a restart: interrupted jobs fail, queued ones resume."""
        with self.db.connect() as con:
            cancelled = "status IN ('queued', 'running') AND cancel_requested"
            con.execute(
                "UPDATE jobs SET status = 'cancelled', stage = NULL, finished_at = ? "
                "WHERE status IN ('queued', 'running') "
                f"AND run_id IN (SELECT id FROM runs WHERE {cancelled})",
                (now(),),
            )
            con.execute(
                "UPDATE runs SET status = 'cancelled', stage = NULL, finished_at = ? "
                f"WHERE {cancelled}",
                (now(),),
            )
            con.execute(
                "UPDATE jobs SET status = 'failed', stage = NULL, finished_at = ?, "
                "message = ? WHERE status = 'running'",
                (now(), "The app stopped while this model was running. Run it again."),
            )
            con.execute("UPDATE runs SET status = 'queued', stage = NULL WHERE status = 'running'")

    def cancel(self, run_id: str) -> None:
        with self.lock, self.db.connect() as con:
            con.execute(
                "UPDATE jobs SET status = 'cancelled', finished_at = ? "
                "WHERE run_id = ? AND status = 'queued'",
                (now(), run_id),
            )
            if self.current == run_id:
                self._cancelled.add(run_id)
                con.execute("UPDATE runs SET cancel_requested = 1 WHERE id = ?", (run_id,))
            else:
                con.execute(
                    "UPDATE runs SET status = 'cancelled', finished_at = ? "
                    "WHERE id = ? AND status IN ('queued', 'running')",
                    (now(), run_id),
                )

    def wait_released(self, run_id: str, timeout: float = 15) -> bool:
        deadline = time.monotonic() + timeout
        while self.current == run_id:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    # --- main loop -----------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            self._close_broken_runs()
            try:
                run = self._claim()
                if run is None:
                    self._wake.wait(1)
                    continue
                self._process(run)
            except process.Stopped:
                pass  # shutting down; recover() tidies up at the next start
            except Exception:
                log.exception("Run failed")
                if self.current:
                    self._broken.add(self.current)
                self._stop.wait(0.5)
            finally:
                if self.current:
                    self._cancelled.discard(self.current)
                    self.current = None

    def _claim(self) -> dict | None:
        with self.lock, self.db.connect() as con:
            row = con.execute(
                "SELECT * FROM runs WHERE status = 'queued' ORDER BY created_at, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            con.execute(
                "UPDATE runs SET status = 'running', started_at = COALESCE(started_at, ?) "
                "WHERE id = ?",
                (now(), row["id"]),
            )
            self.current = row["id"]
            run = dict(row)
        run["clips"] = json.loads(run["snapshot"])["clips"]
        run["clone_text"] = clone_text(json.loads(run["snapshot"]))
        return run

    def _close_broken_runs(self) -> None:
        """Mark runs that hit an internal error. Retries while the database is unwritable."""
        for run_id in list(self._broken):
            try:
                self._fail_run(run_id)
                self._broken.discard(run_id)
            except Exception:
                log.exception("Could not record a failed run yet")

    def _fail_run(self, run_id: str) -> None:
        with self.db.connect() as con:
            con.execute(
                "UPDATE jobs SET status = 'failed', message = 'The app hit an internal error.' "
                "WHERE run_id = ? AND status IN ('queued', 'running')",
                (run_id,),
            )
            con.execute(
                "UPDATE runs SET status = 'failed', stage = NULL, error = ?, finished_at = ? "
                "WHERE id = ?",
                ("The app hit an internal error. See the container log.", now(), run_id),
            )

    def _should_stop(self, run_id: str) -> Callable[[], bool]:
        return lambda: self._stop.is_set() or run_id in self._cancelled

    def _process(self, run: dict) -> None:
        run_id = run["id"]
        stop = self._should_stop(run_id)
        while not stop():
            with self.db.connect() as con:
                job = con.execute(
                    "SELECT * FROM jobs WHERE run_id = ? AND status = 'queued' ORDER BY position",
                    (run_id,),
                ).fetchone()
            if job is None:
                break
            self._run_job(run, dict(job))
        for step in (self._align, self._judge_clones):
            if stop():
                break
            try:
                step(run)
            except process.Stopped:
                break
            except Exception as exc:  # extras never fail a run; their fields stay null
                log.warning("%s failed: %s", step.__name__.strip("_"), self._clean(str(exc)))
        if self._stop.is_set():
            raise process.Stopped
        self._finalize(run_id)

    def _set_stage(self, run_id: str, stage: str) -> None:
        """What happens after the last job: "aligning" or "comparing_voices"."""
        with self.db.connect() as con:
            con.execute("UPDATE runs SET stage = ? WHERE id = ?", (stage, run_id))

    def _finalize(self, run_id: str) -> None:
        cancelled = run_id in self._cancelled
        with self.db.connect() as con:
            done = con.execute(
                "SELECT COUNT(*) FROM jobs WHERE run_id = ? AND status = 'done'", (run_id,)
            ).fetchone()[0]
            status = "cancelled" if cancelled else "done" if done else "failed"
            error = None
            if status == "failed":
                error = "No model finished. See the message next to each model."
            con.execute(
                "UPDATE runs SET status = ?, stage = NULL, error = ?, finished_at = ? WHERE id = ?",
                (status, error, now(), run_id),
            )

    # --- jobs ----------------------------------------------------------------

    def _update_job(self, job_id: str, **fields) -> None:
        columns = ", ".join(f"{name} = ?" for name in fields)
        with self.db.connect() as con:
            con.execute(f"UPDATE jobs SET {columns} WHERE id = ?", (*fields.values(), job_id))

    def _run_job(self, run: dict, job: dict) -> None:
        model = json.loads(job["model"])
        self._update_job(job["id"], status="running", started_at=now(), progress=0.0)
        last = [0.0, None]

        def on_stage(stage: str, progress: float | None, message: str | None) -> None:
            # Install logs are chatty, so limit writes within one stage.
            if stage == last[1] == "installing" and time.monotonic() - last[0] < 0.3:
                return
            last[:] = [time.monotonic(), stage]
            self._update_job(
                job["id"], stage=stage, progress=progress, message=self._clean(message)
            )

        try:
            handler = self._asr_job if job["task"] == "asr" else self._tts_job
            metrics, result = handler(run, job, model, on_stage)
            self._update_job(
                job["id"],
                status="done",
                stage=None,
                progress=1.0,
                message=None,
                metrics=json.dumps(metrics),
                result=json.dumps(result),
                finished_at=now(),
            )
        except process.Stopped:
            if self._stop.is_set():
                raise
            self._update_job(job["id"], status="cancelled", stage=None, finished_at=now())
        except (JobError, envs.InstallError) as exc:
            self._finish_failed(job["id"], str(exc))
        except Exception as exc:
            log.exception("Job failed")
            self._finish_failed(job["id"], f"Something went wrong: {exc}")

    def _finish_failed(self, job_id: str, message: str) -> None:
        self._update_job(
            job_id, status="failed", stage=None, message=self._clean(message), finished_at=now()
        )

    def _clean(self, message: str | None) -> str | None:
        if message and self.settings.hf_token:
            message = message.replace(self.settings.hf_token, "***")
        return message[-2000:] if message else message

    # --- worker --------------------------------------------------------------

    def _worker(
        self,
        run_id: str,
        task: str,
        model: dict,
        work: Path,
        payload: dict,
        on_stage: Callable = lambda *_: None,
    ) -> dict:
        """Start one worker process for `task` and return its result."""
        settings = self.settings
        should_stop = self._should_stop(run_id)
        adapter = {"align": "align", "similarity": "similarity"}.get(task, model.get("adapter"))
        if settings.fake_models:
            adapter, python = "fake", sys.executable
        else:
            env_name = model.get("env") if task in ("asr", "tts") else "main"
            python = str(
                envs.ensure(
                    settings,
                    env_name,
                    should_stop,
                    lambda message, progress: on_stage("installing", progress, message),
                    IDLE_TIMEOUT_S,
                )
            )
        work.mkdir(parents=True, exist_ok=True)
        (work / "result.json").unlink(missing_ok=True)
        spec = {k: model[k] for k in ("id", "revision", "files") if model.get(k) is not None}
        request = {
            "task": task,
            "adapter": adapter,
            "model": {"revision": None, **spec},
            "device": settings.accel,
            "threads": settings.threads,
            "out_dir": str(work),
            **payload,
        }
        request_file = work / "request.json"
        request_file.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")

        env = process.clean_env(*WORKER_SETTINGS, prefixes=("CUDA_", "NVIDIA_"))
        env["PYTHONPATH"] = str(settings.worker_dir)
        env["HF_HOME"] = str(settings.data_dir / "hf")
        env["PYTHONUNBUFFERED"] = "1"
        if settings.hf_token:
            env["HF_TOKEN"] = settings.hf_token

        self._drop_partial_downloads()
        last_event: dict = {}
        logs = process.tail()

        def on_line(line: str, is_stdout: bool) -> None:
            event = None
            if is_stdout and line.startswith("{"):
                try:
                    event = json.loads(line)
                except ValueError:
                    pass
            if not isinstance(event, dict) or "event" not in event:
                logs.append(line.strip()[:300])
            elif event["event"] == "stage":
                on_stage(event.get("stage"), event.get("progress"), event.get("message"))
            else:
                last_event.update(event)

        command = [python, "-m", "cyc_worker", "--request", str(request_file)]
        try:
            code = process.run(command, env, should_stop, on_line, IDLE_TIMEOUT_S)
        except process.Silent:
            raise JobError("The model stopped responding and was shut down.") from None
        finally:
            self._drop_partial_downloads()
        if code in (-9, 137) or last_event.get("kind") == "memory":
            raise JobError(OUT_OF_MEMORY)
        detail = "\n".join(logs)
        if last_event.get("event") == "error":
            message = str(last_event.get("message") or "The model failed.")
            if last_event.get("kind") == "crash" and detail:
                message += "\n" + detail
            raise JobError(self._clean(message))
        result_file = work / "result.json"
        if code or last_event.get("event") != "result" or not result_file.is_file():
            raise JobError(self._clean("The model stopped unexpectedly.\n" + detail))
        return json.loads(result_file.read_text(encoding="utf-8"))

    def _drop_partial_downloads(self) -> None:
        """A stopped download is never resumed, so its partial files only take up disk space.

        Safe because workers run one at a time.
        """
        for path in (self.settings.data_dir / "hf").rglob("*.incomplete"):
            path.unlink(missing_ok=True)

    def _clip_payload(self, run: dict, clips: list[dict]) -> list[dict]:
        data = self.settings.data_dir
        return [
            {
                "id": c["id"],
                "wav": str(data / c["path"]),
                "wav_16k": str(data / c["path_16k"]),
                "transcript": c["transcript"],
            }
            for c in clips
        ]

    def _run_dir(self, run_id: str) -> Path:
        return self.settings.data_dir / "runs" / run_id

    def _asr_job(self, run: dict, job: dict, model: dict, on_stage) -> tuple[dict, dict]:
        language = run["language"] if run["language_mode"] == "set" else None
        payload = {"language": language, "clips": self._clip_payload(run, run["clips"])}
        out = self._worker(
            run["id"], "asr", model, self._run_dir(run["id"]) / job["id"], payload, on_stage
        )
        heard = {c["clip_id"]: c for c in out["clips"]}
        scored, clips = [], []
        for clip in run["clips"]:
            if clip["id"] not in heard:
                raise JobError("The model did not return a transcript for every clip.")
            answer = heard[clip["id"]]
            score = scoring.score_clip(clip["transcript"], answer["text"], answer.get("words"))
            scored.append(score)
            clips.append(
                {
                    "clip_id": clip["id"],
                    "text": answer["text"],
                    "language": answer.get("language"),
                    "inference_s": answer.get("inference_s"),
                    **{
                        k: score[k]
                        for k in ("wer", "cer", "errors", "ref_words", "words", "missed")
                    },
                }
            )
        inference = _sum([c.get("inference_s") for c in out["clips"]])
        audio_s = round(sum(c["duration_s"] for c in run["clips"]), 3)
        confidences = [
            w["confidence"] for c in clips for w in c["words"] if w["confidence"] is not None
        ]
        detected = [c["language"] for c in clips]
        correct = None
        if language is None and all(detected):
            correct = all(d == run["language"] for d in detected)
        metrics = {
            **scoring.pooled(scored),
            "load_s": out.get("load_s"),
            "inference_s": inference,
            "audio_s": audio_s,
            "realtime_factor": _ratio(inference, audio_s),
            "peak_memory_gb": out.get("peak_memory_gb"),
            "precision": out.get("precision"),
            "device": self.settings.accel,
            "mean_confidence": (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            ),
            "language_correct": correct,
        }
        return metrics, {"clips": clips}

    def _has_consent(self, run: dict) -> bool:
        with self.db.connect() as con:
            row = con.execute(
                "SELECT consent FROM characters WHERE id = ?", (run["character_id"],)
            ).fetchone()
        return bool(row and row["consent"])

    def _tts_job(self, run: dict, job: dict, model: dict, on_stage) -> tuple[dict, dict]:
        if not self._has_consent(run):
            raise JobError(NO_CONSENT)
        reference, held_out = pick_reference(run["clips"]), run["clips"][-1]
        clone_id = new_id()
        work = self._run_dir(run["id"]) / job["id"]
        payload = {
            "language": run["language"],
            "clips": self._clip_payload(run, [reference]),
            "synth": [{"id": clone_id, "text": run["clone_text"]}],
        }
        out = self._worker(run["id"], "tts", model, work, payload, on_stage)
        output = next((o for o in out["outputs"] if o["id"] == clone_id), None)
        path = Path(output["path"]).resolve() if output else None
        if not path or not path.is_file() or not path.is_relative_to(work.resolve()):
            raise JobError("The model did not produce any audio.")
        if not self._has_consent(run):  # withdrawn while the model was working
            shutil.rmtree(work, ignore_errors=True)
            raise JobError(NO_CONSENT)
        try:
            audio.matched_copy(path, play_path(path))
            held_out_wav = self.settings.data_dir / held_out["path"]
            audio.matched_copy(held_out_wav, self._run_dir(run["id"]) / REFERENCE_COPY)
        except audio.AudioError:
            raise JobError("The cloned audio could not be read.") from None
        with self.db.connect() as con:
            con.execute(
                "INSERT INTO clones (id, job_id, run_id, label, path, text, duration_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    clone_id,
                    job["id"],
                    run["id"],
                    model["clone_label"],
                    str(path.relative_to(self.settings.data_dir)),
                    run["clone_text"],
                    output.get("duration_s"),
                ),
            )
        inference, audio_s = output.get("inference_s"), output.get("duration_s")
        metrics = {
            "load_s": out.get("load_s"),
            "inference_s": inference,
            "audio_s": audio_s,
            "realtime_factor": _ratio(inference, audio_s),
            "peak_memory_gb": out.get("peak_memory_gb"),
            "device": self.settings.accel,
        }
        return metrics, {"clone_id": clone_id, "reference_clip_id": reference["id"]}

    # --- after the jobs ------------------------------------------------------

    def _shared_model(self) -> dict:
        model = catalog.get(self.db, ALIGN_MODEL)
        if model is None:
            raise JobError("The shared aligner model is missing from the catalog.")
        return model

    def _done_asr_jobs(self, run_id: str) -> list[sqlite3.Row]:
        with self.db.connect() as con:
            return con.execute(
                "SELECT * FROM jobs WHERE run_id = ? AND task = 'asr' AND status = 'done' "
                "ORDER BY position",
                (run_id,),
            ).fetchall()

    def _align(self, run: dict) -> None:
        """Time every hypothesis with the shared aligner."""
        results = {job["id"]: json.loads(job["result"]) for job in self._done_asr_jobs(run["id"])}
        targets = {
            f"{job_id}-{clip['clip_id']}": clip
            for job_id, result in results.items()
            for clip in result["clips"]
            if clip["words"]
        }
        if not targets:
            return
        self._set_stage(run["id"], "aligning")
        payload = {
            "language": run["language"],
            "clips": self._clip_payload(run, run["clips"]),
            "texts": [
                {"id": key, "clip_id": clip["clip_id"], "words": [w["text"] for w in clip["words"]]}
                for key, clip in targets.items()
            ],
        }
        work = self._run_dir(run["id"]) / "align"
        out = self._worker(run["id"], "align", self._shared_model(), work, payload)
        for item in out["texts"]:
            for word, span in zip(targets[item["id"]]["words"], item["words"], strict=False):
                word["aligned"] = span
        for job_id, result in results.items():
            self._update_job(job_id, result=json.dumps(result))

    def _judge_clones(self, run: dict) -> None:
        """Speaker similarity, and what a recognition model hears in each clone."""
        with self.db.connect() as con:
            clones = con.execute("SELECT * FROM clones WHERE run_id = ?", (run["id"],)).fetchall()
        if not clones:
            return
        self._set_stage(run["id"], "comparing_voices")
        data = self.settings.data_dir
        work = self._run_dir(run["id"]) / "judge"
        work.mkdir(parents=True, exist_ok=True)
        heard_clips = []
        for clone in clones:
            resampled = work / f"{clone['id']}.wav"
            audio.resample_16k(data / clone["path"], resampled)
            heard_clips.append(
                {
                    "id": clone["id"],
                    "wav": str(data / clone["path"]),
                    "wav_16k": str(resampled),
                    "transcript": clone["text"],
                }
            )
        held_out = str(data / run["clips"][-1]["path_16k"])
        try:
            self._similarity(run, work / "similarity", held_out, heard_clips)
        except (JobError, envs.InstallError) as exc:
            log.warning("Similarity failed: %s", exc)
        self._misheard(run, work / "misheard", heard_clips)

    def _similarity(self, run: dict, work: Path, held_out: str, clips: list[dict]) -> None:
        pairs = [{"id": c["id"], "a": held_out, "b": c["wav_16k"]} for c in clips]
        out = self._worker(run["id"], "similarity", self._shared_model(), work, {"pairs": pairs})
        with self.db.connect() as con:
            for pair in out["pairs"]:
                con.execute(
                    "UPDATE clones SET similarity = ? WHERE id = ?", (pair["score"], pair["id"])
                )

    def _misheard(self, run: dict, work: Path, clips: list[dict]) -> None:
        jobs = [
            j for j in self._done_asr_jobs(run["id"]) if json.loads(j["metrics"])["wer"] is not None
        ]
        if jobs:
            best = min(jobs, key=lambda j: json.loads(j["metrics"])["wer"])
            model = json.loads(best["model"])
        else:
            model = {**self._shared_model()}
        payload = {"language": run["language"], "clips": clips}
        out = self._worker(run["id"], "asr", model, work, payload)
        texts = {c["id"]: c["transcript"] for c in clips}
        with self.db.connect() as con:
            for answer in out["clips"]:
                errors = scoring.error_count(texts[answer["clip_id"]], answer["text"])
                con.execute(
                    "UPDATE clones SET misheard = ? WHERE id = ?", (errors, answer["clip_id"])
                )


def remove_run_files(settings: Settings, run_id: str) -> None:
    shutil.rmtree(settings.data_dir / "runs" / Path(run_id).name, ignore_errors=True)
