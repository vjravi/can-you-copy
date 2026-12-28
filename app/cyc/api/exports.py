from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from cyc.api import db_of
from cyc.export import data, pdf

router = APIRouter()


def _attachment(run_id: str, kind: str) -> dict:
    return {"Content-Disposition": f'attachment; filename="can-you-copy-{run_id}.{kind}"'}


@router.get("/runs/{run_id}/export.json")
def export_json(run_id: str, request: Request):
    report = data.report(db_of(request), run_id)
    return JSONResponse(report, headers=_attachment(report["run"]["id"], "json"))


@router.get("/runs/{run_id}/export.pdf")
def export_pdf(run_id: str, request: Request):
    report = data.report(db_of(request), run_id)
    return Response(
        pdf.render(report),
        media_type="application/pdf",
        headers=_attachment(report["run"]["id"], "pdf"),
    )
