from cyc.export import pdf


def report(revealed=True, transcript="Die Größe der Straße. Ünïcödé ß " * 40 + "x" * 600):
    words = [
        {"text": "<b>Größe</b>", "op": "sub", "ref": "Größe & mehr"},
        {"text": "漢字🎙", "op": "ins", "ref": None},
    ]
    clip = {"clip_id": "c1", "wer": 0.5, "words": words, "missed": [{"ref": "ß", "after_word": -1}]}
    metrics = {
        "wer": 0.5, "wer_low": 0.1, "wer_high": 0.9, "cer": None,
        "errors": {"sub": 1, "del": 1, "ins": 1, "total": 3}, "realtime_factor": None,
    }  # fmt: skip
    model = {"name": "Très grand modèle", "confidence": "derived"}
    rating = {"like_me": 5, "natural": None, "overall": 2, "notes": "Schön & <gut> " * 50}
    clone = {"label": "Voice A", "rating": rating}
    if revealed:
        clone |= {"model": model, "similarity": None, "misheard": 0}
    return {
        "exported_at": "2026-01-02T00:00:00Z",
        "system": {"accelerator": "cpu", "memory_total_gb": 8.0},
        "run": {
            "language": "de",
            "status": "done",
            "created_at": "2026-01-02T00:00:00Z",
            "character": {"name": "Jürgen <script>"},
            "clips": [{"id": "c1", "reference": transcript}],
            "jobs": [
                {
                    "task": "asr",
                    "status": "done",
                    "model": model,
                    "metrics": metrics,
                    "result": {"clips": [clip]},
                },
                {
                    "task": "asr",
                    "status": "failed",
                    "model": model,
                    "metrics": None,
                    "result": None,
                },
            ],
        },  # fmt: skip
        "clones": {"revealed": revealed, "text": transcript, "clones": [clone]},
    }


def test_pdf_renders_long_and_unusual_text():
    for revealed in (True, False):
        data = pdf.render(report(revealed))
        assert data.startswith(b"%PDF") and b"NotoSans" in data


def test_text_is_escaped_and_missing_glyphs_replaced():
    assert pdf.clean("Größe ß é <b> & 漢") == "Größe ß é &lt;b&gt; &amp; \ufffd"


def test_long_notes_transcripts_and_names_fit_on_pages():
    for revealed in (True, False):
        content = report(revealed, transcript="Donaudampfschifffahrtsgesellschaft " * 30)
        clone = content["clones"]["clones"][0]
        clone["rating"]["notes"] = ("Wirklich wunderbar " * 200)[:2000]
        clone["label"] = "Voice A"
        content["run"]["character"]["name"] = "N" * 80
        content["run"]["jobs"][0]["model"] = {"name": "M" * 96, "confidence": "derived"}
        content["run"]["clips"] *= 10
        content["clones"]["clones"] = [clone, {**clone, "label": "Voice B"}]
        if revealed:
            clone["model"] = {"name": "M" * 96, "confidence": "none"}
        assert pdf.render(content).startswith(b"%PDF")


def test_a_perfect_model_ranks_first():
    def job(name, wer):
        errors = {"total": 0, "sub": 0, "del": 0, "ins": 0}
        metrics = {
            "wer": wer, "wer_low": None, "wer_high": None, "cer": wer,
            "errors": errors, "realtime_factor": None,
        }  # fmt: skip
        return {"status": "done", "model": {"name": name, "confidence": "derived"},
                "metrics": metrics}  # fmt: skip

    table = pdf._summary([job("unknown", None), job("bad", 0.5), job("perfect", 0.0)])
    assert [row[0].text for row in table._cellvalues[1:]] == ["perfect", "bad", "unknown"]
