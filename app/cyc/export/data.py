"""What an export contains: results, no audio, and no more about the machine than needed."""

import json

from cyc import __version__, views
from cyc.api import one
from cyc.db import Database, now


def report(db: Database, run_id: str) -> dict:
    with db.connect() as con:
        con.execute("BEGIN")
        row = one(con, f"{views.RUN_SELECT} WHERE r.id = ?", (run_id,), "run")
        run = views.run_json(con, row)
        clones = views.clones_json(con, row)
    for clip in run["clips"]:
        del clip["audio_url"]
    for clone in clones["clones"]:
        del clone["audio_url"]
    machine = json.loads(row["system"])
    return {
        "app": "Can You Copy",
        "version": __version__,
        "exported_at": now(),
        "system": {k: machine.get(k) for k in ("accelerator", "gpu_memory_gb", "memory_total_gb")},
        "run": run,
        "clones": clones,
    }
