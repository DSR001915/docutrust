"""
DocuTrust FastAPI application.

Routes:
  POST   /api/upload                  -- upload a PDF, runs the ingestion pipeline
  GET    /api/documents               -- list ingested documents
  DELETE /api/documents/{document_id} -- remove a document and all its chunks
  DELETE /api/documents               -- clear the whole library
  POST   /api/query                   -- ask a question, returns the full CRAG result (blocking)
  GET    /api/trace/{run_id}          -- fetch a previously-run query's full trace
  GET    /api/runs                    -- recent runs
  WS     /ws/query                    -- ask a question, stream node-by-node trace events live
  GET    /api/health                  -- liveness check + which providers are active

Static files (frontend/) are mounted at / so this single process serves
both the API and the UI -- no separate frontend server needed for the demo.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import get_settings
from backend.db.document_store import delete_all_document_metadata, delete_document_metadata, list_documents
from backend.db.trace_logger import get_run_trace, list_recent_runs
from backend.graph.query_service import run_query, run_query_streaming
from backend.ingestion.service import ingest_pdf
from backend.ingestion.vector_store import get_vector_store

logger = logging.getLogger("docutrust")
settings = get_settings()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_QUERY_CHARS = 1000

app = FastAPI(title="DocuTrust", description="Self-correcting RAG platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo project; tighten this for any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class QueryRequest(BaseModel):
    query: str


def _validate_query(query: str) -> str:
    query = (query or "").strip()
    if not query:
        raise ValueError("Please type a question first.")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"Questions are limited to {MAX_QUERY_CHARS} characters.")
    return query


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "provider_mode": settings.docutrust_provider_mode,
        "llm_provider": settings.llm_provider,
        "web_search_provider": settings.web_search_provider,
        "indexed_chunks": get_vector_store().document_count(),
    }


# Plain `def` (not `async def`): ingestion is CPU-bound and fully synchronous
# (parse, chunk, embed, write to Chroma/Mongo). FastAPI runs sync routes in
# its threadpool, so a large upload no longer blocks the event loop and
# freezes every other request and WebSocket stream.
@app.post("/api/upload")
def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp_path = tmp.name
    try:
        size = 0
        header = b""
        with tmp:
            while chunk := file.file.read(1024 * 1024):
                if not header:
                    header = chunk[:5]
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is too large. The limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    )
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="The file is empty.")
        if header != b"%PDF-":
            raise HTTPException(status_code=400, detail="This file isn't a valid PDF.")

        try:
            return ingest_pdf(tmp_path, original_filename=filename)
        except ValueError as exc:
            # parse_pdf raises ValueError for image-only/no-text PDFs -- a
            # client-correctable input problem, so 400 rather than 500.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ingestion failed for %s", filename)
            raise HTTPException(
                status_code=422, detail="This PDF couldn't be read. It may be damaged or password-protected."
            ) from exc
    finally:
        os.unlink(tmp_path)


@app.get("/api/documents")
def get_documents():
    """The library, reconciled across both stores. The vector store decides
    what is searchable; the metadata store adds upload times. A metadata
    record whose chunks are missing (e.g. uploaded while the app used a
    different Chroma directory) is returned with searchable=False so the
    user can see it and remove it, instead of it silently answering nothing."""
    indexed = get_vector_store().list_documents()
    metadata = {d["document_id"]: d for d in list_documents()}

    documents = []
    for doc_id, meta in metadata.items():
        live = indexed.get(doc_id)
        documents.append(
            {
                "document_id": doc_id,
                "filename": meta.get("filename", "document.pdf"),
                "page_count": live["page_count"] if live else meta.get("page_count", 0),
                "chunk_count": live["chunk_count"] if live else 0,
                "uploaded_at": meta.get("uploaded_at"),
                "searchable": live is not None,
            }
        )
    for doc_id, live in indexed.items():
        if doc_id not in metadata:
            documents.append({"document_id": doc_id, **live, "uploaded_at": None, "searchable": True})

    documents.sort(key=lambda d: d["uploaded_at"] or 0, reverse=True)
    return {"documents": documents}


@app.delete("/api/documents")
def clear_documents():
    removed_chunks = get_vector_store().clear()
    delete_all_document_metadata()
    return {"cleared": True, "removed_chunks": removed_chunks}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str):
    get_vector_store().delete_document(document_id)
    delete_document_metadata(document_id)
    return {"deleted": document_id}


@app.post("/api/query")
def post_query(request: QueryRequest):
    try:
        query = _validate_query(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_query(query)


@app.get("/api/trace/{run_id}")
def get_trace(run_id: str):
    trace = get_run_trace(run_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"No run found with id {run_id}")
    return trace


@app.get("/api/runs")
def get_recent_runs():
    return {"runs": list_recent_runs(limit=20)}


@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            try:
                query = _validate_query(payload.get("query", "") if isinstance(payload, dict) else "")
            except ValueError as exc:
                await websocket.send_json({"type": "error", "data": str(exc)})
                continue

            async def on_step(event: dict):
                await websocket.send_json(event)

            try:
                await run_query_streaming(query, on_step)
            except WebSocketDisconnect:
                raise
            except Exception:  # noqa: BLE001 - report to client instead of dropping connection
                logger.exception("Query failed: %r", query)
                await websocket.send_json(
                    {"type": "error", "data": "Something went wrong while answering. Please try again."}
                )
    except WebSocketDisconnect:
        pass


# --- Static frontend -------------------------------------------------------
# Mounted last so it doesn't shadow the /api and /ws routes above.
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
