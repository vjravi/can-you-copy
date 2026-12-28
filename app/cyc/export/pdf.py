"""The PDF report."""

import io
from functools import partial
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from cyc.config import LANGUAGES

FONTS = Path(__file__).parents[1] / "data" / "fonts"
FONT, BOLD = "NotoSans", "NotoSans-Bold"
pdfmetrics.registerFont(TTFont(FONT, FONTS / "NotoSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont(BOLD, FONTS / "NotoSans-Bold.ttf"))
pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)
_GLYPHS = pdfmetrics.getFont(FONT).face.charToGlyph

DARK, TEAL, CORAL = (colors.HexColor(c) for c in ("#0b3f49", "#0f5663", "#e0705c"))
INK, MUTED = colors.HexColor("#1d2b2f"), colors.HexColor("#5b6b70")
LINE, TINT = colors.HexColor("#dce6e8"), colors.HexColor("#f3f7f8")
ERROR = "#b3361f"
MARGIN = 16 * mm
BAND = 22 * mm
NA = "Not available"
CONFIDENCE = {
    "word": "Per word",
    "derived": "From token logprobs",
    "none": "Not exposed",
    "todo": "Not read yet",
}

BODY = ParagraphStyle("body", fontName=FONT, fontSize=9.5, leading=14, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=11)
NOTE = ParagraphStyle("note", parent=SMALL, textColor=MUTED)
HEAD = ParagraphStyle("head", parent=SMALL, fontName=BOLD, textColor=DARK)
TITLE = ParagraphStyle("title", parent=BODY, fontName=BOLD, fontSize=16, leading=21, textColor=DARK)
H2 = ParagraphStyle("h2", parent=TITLE, fontSize=12, leading=16, spaceBefore=14, spaceAfter=6)


def clean(value) -> str:
    """Make any text safe for a Paragraph: known glyphs only, markup escaped."""
    text = " ".join(str(value).split())
    return escape("".join(c if ord(c) in _GLYPHS else "\ufffd" for c in text))


def percent(value: float | None) -> str:
    return NA if value is None else f"{value * 100:.1f}%"


def number(value, digits: int = 2) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def _logo(canvas, x: float, y: float, size: float) -> None:
    canvas.saveState()
    canvas.translate(x, y + size)
    canvas.scale(size / 48, -size / 48)  # same coordinates as logo.svg
    canvas.setStrokeColor(CORAL)
    canvas.setLineWidth(3)
    canvas.setLineCap(1)
    back = canvas.beginPath()
    back.moveTo(17, 5)
    back.lineTo(37, 5)
    back.curveTo(41, 5, 44, 8, 44, 12)
    back.lineTo(44, 25)
    back.curveTo(44, 27.5, 43, 29.5, 41, 30.7)
    canvas.drawPath(back)
    canvas.setFillColor(TEAL)
    canvas.roundRect(4, 12, 34, 27, 7, stroke=0, fill=1)
    tail = canvas.beginPath()
    tail.moveTo(11, 38)
    tail.lineTo(20, 38)
    tail.lineTo(11, 45)
    tail.close()
    canvas.drawPath(tail, stroke=0, fill=1)
    canvas.setStrokeColor(colors.white)
    canvas.setLineWidth(2.8)
    for bar_x, top, height in ((12.5, 23.5, 4), (18.2, 19.5, 12), (23.9, 22, 7), (29.6, 18.5, 14)):
        canvas.line(bar_x, top, bar_x, top + height)
    canvas.restoreState()


def _page(canvas, doc, exported: str) -> None:
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(DARK)
    canvas.rect(0, height - BAND, width, BAND, stroke=0, fill=1)
    _logo(canvas, MARGIN, height - BAND + 5 * mm, 12 * mm)
    canvas.setFillColor(colors.white)
    canvas.setFont(BOLD, 17)
    canvas.drawString(MARGIN + 16 * mm, height - BAND + 8.3 * mm, "Can You Copy")
    canvas.setFont(FONT, 8.5)
    canvas.drawRightString(width - MARGIN, height - BAND + 8.6 * mm, "Test report")
    canvas.setFillColor(MUTED)
    canvas.setFont(FONT, 7.5)
    canvas.drawString(MARGIN, 9 * mm, f"Exported {exported}")
    canvas.drawRightString(width - MARGIN, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _table(rows: list[list], widths: list[float]) -> Table:
    width = A4[0] - 2 * MARGIN
    data = [[Paragraph(cell, HEAD) for cell in rows[0]]]
    data += [[Paragraph(cell, SMALL) for cell in row] for row in rows[1:]]
    table = Table(data, colWidths=[w * width for w in widths], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TINT),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def marked(clip: dict) -> str:
    """What a model heard, with its mistakes marked."""
    missed: dict[int, list[str]] = {}
    for item in clip["missed"]:
        missed.setdefault(item["after_word"], []).append(item["ref"])

    def gap(index: int) -> list[str]:
        return [
            f'<font color="{ERROR}">[missed: <strike>{clean(ref)}</strike>]</font>'
            for ref in missed.get(index, [])
        ]

    parts = gap(-1)
    for index, word in enumerate(clip["words"]):
        text = clean(word["text"])
        if word["op"] == "sub":
            text = f'<font color="{ERROR}"><u>{text}</u> [said: {clean(word["ref"])}]</font>'
        elif word["op"] == "ins":
            text = f'<font color="{ERROR}"><u>{text}</u> [extra]</font>'
        parts.append(text)
        parts += gap(index)
    return " ".join(parts) or "(nothing)"


def _summary(jobs: list[dict]) -> Table:
    unfinished: list[int] = []
    rows = [["Model", "WER", "95% range", "CER", "Errors", "Confidence", "Speed (RTF)"]]

    def rank(job: dict) -> float:
        wer = (job["metrics"] or {}).get("wer")
        return float("inf") if wer is None else wer

    for job in sorted(jobs, key=rank):
        m = job["metrics"]
        name = clean(job["model"]["name"])
        if not m:
            unfinished.append(len(rows))
            reason = (job.get("message") or "").split("\n")[0][:200]
            text = f"{job['status'].capitalize()}. {reason}".strip()
            rows.append([name, clean(text), "", "", "", "", ""])
            continue
        e = m["errors"]
        span = NA
        if m["wer_low"] is not None:
            span = f"{percent(m['wer_low'])} to {percent(m['wer_high'])}"
        rows.append(
            [
                name,
                percent(m["wer"]),
                span,
                percent(m["cer"]),
                f"{e['total']} ({e['sub']} wrong, {e['del']} missed, {e['ins']} extra)",
                CONFIDENCE.get(job["model"]["confidence"], NA),
                number(m["realtime_factor"]),
            ]
        )
    table = _table(rows, [0.22, 0.09, 0.14, 0.08, 0.2, 0.15, 0.12])
    table.setStyle(TableStyle([("SPAN", (1, i), (-1, i)) for i in unfinished]))
    return table


def _clones(clones: dict) -> list:
    revealed = clones["revealed"]
    header = ["Voice", "Like me", "Natural", "Overall"]
    widths = [0.25, 0.25, 0.25, 0.25]
    if revealed:
        header = ["Voice", "Model", "Like me", "Natural", "Overall", "Similarity", "Misheard"]
        widths = [0.11, 0.31, 0.11, 0.12, 0.11, 0.12, 0.12]
    rows = [header]
    for clone in clones["clones"]:
        rating = clone["rating"]
        scores = [
            "Not rated" if rating[k] is None else f"{rating[k]} of 5"
            for k in ("like_me", "natural", "overall")
        ]
        row = [clean(clone["label"]), *scores]
        if revealed:
            row.insert(1, clean(clone["model"]["name"]))
            misheard = clone["misheard"]
            heard = NA if misheard is None else f"{misheard} word{'' if misheard == 1 else 's'}"
            row += [number(clone["similarity"]), heard]
        rows.append(row)
    flow = [
        Paragraph("Cloned voices", H2),
        Paragraph(f"Every voice says: {clean(clones['text'])}", BODY),
        Spacer(1, 6),
        _table(rows, widths),
    ]
    # Notes can be long, and a table row cannot break over pages; paragraphs can.
    for clone in clones["clones"]:
        if notes := clone["rating"]["notes"]:
            flow += [
                Spacer(1, 4),
                Paragraph(f"<b>{clean(clone['label'])}, your notes:</b> {clean(notes)}", SMALL),
            ]
    if not revealed:
        flow += [Spacer(1, 4), Paragraph("Model names are hidden until you reveal them.", NOTE)]
    return flow


METHODS = (
    "Word error rate (WER) is the number of wrong, missed and extra words divided by the words "
    "you said, pooled over all clips. CER is the same for characters. Text is compared in lower "
    "case without punctuation; numbers are not rewritten.",
    "The 95% range is a bootstrap over clips. With fewer than five clips, or when every clip has "
    "the same rate, it is a Wilson interval. A few sentences are a small sample, so small "
    "differences mean little.",
    "Confidence scores are not comparable between models. Times from the shared aligner are never "
    "used as confidence.",
    "RTF is processing time divided by audio length: below 1 is faster than real time.",
    "Speaker similarity is the cosine similarity between speaker embeddings of your real "
    "recording and the clone. Misheard counts word errors when a recognition model listens to "
    "the clone. Ratings are your own opinion.",
)


def render(report: dict) -> bytes:
    run, machine = report["run"], report["system"]
    jobs = [j for j in run["jobs"] if j["task"] == "asr"]
    memory = machine.get("memory_total_gb")
    where = "NVIDIA GPU" if machine.get("accelerator") == "cuda" else "CPU"
    facts = [
        clean(LANGUAGES.get(run["language"], run["language"])),
        f"{len(run['clips'])} clips",
        f"run on {where}" + (f" with {memory:g} GB memory" if memory else ""),
        clean(run["created_at"][:10]),
        clean(run["status"]),
    ]
    flow: list = [
        Paragraph(clean(run["character"]["name"]), TITLE),
        Paragraph(", ".join(facts), NOTE),
    ]
    if jobs:
        flow += [Paragraph("Speech recognition", H2), _summary(jobs)]
        flow.append(Paragraph("Sentence by sentence", H2))
        for i, clip in enumerate(run["clips"], 1):
            flow += [
                CondPageBreak(30 * mm),
                Paragraph(f"<b>{i}. You said:</b> {clean(clip['reference'])}", BODY),
                Spacer(1, 3),
            ]
            for job in jobs:
                if not job["result"]:
                    continue
                heard = next(c for c in job["result"]["clips"] if c["clip_id"] == clip["id"])
                flow.append(
                    Paragraph(
                        f'<font name="{BOLD}">{clean(job["model"]["name"])}</font> '
                        f"({percent(heard['wer'])}): {marked(heard)}",
                        SMALL,
                    )
                )
                flow.append(Spacer(1, 2))
            flow.append(Spacer(1, 8))
    if report["clones"]["clones"]:
        flow += _clones(report["clones"])
    flow += [CondPageBreak(45 * mm), Paragraph("How to read this", H2)]
    flow += [Paragraph(text, NOTE) for text in METHODS]

    out = io.BytesIO()
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=BAND + 8 * mm,
        bottomMargin=16 * mm,
        title="Can You Copy report",
        author="Can You Copy",
    )
    page = partial(_page, exported=report["exported_at"][:10])
    doc.build(flow, onFirstPage=page, onLaterPages=page)
    return out.getvalue()
