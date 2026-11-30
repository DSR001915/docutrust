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

import asyncio
import hmac
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import get_settings
from backend.db.document_store import delete_all_document_metadata, delete_document_metadata, list_documents
from backend.db.trace_logger import get_run_trace, list_recent_runs
from backend.graph.query_service import run_query, run_query_streaming
from backend.graph.web_search import get_web_search
from backend.ingestion.embedder import get_embedder
from backend.ingestion.service import ingest_pdf
from backend.ingestion.vector_store import get_vector_store
from backend.llm.provider import LLMError, get_llm
from backend.reranker.cross_encoder import MockReranker, get_reranker

logger = logging.getLogger("docutrust")
settings = get_settings()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_QUERY_CHARS = 1000
ACCESS_KEY_HEADER = "X-DocuTrust-Key"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load models in the background at startup, so the first question
    doesn't pay for it and /api/health reports what is really running."""
    def _load():
        for factory in (get_embedder, get_reranker, get_llm, get_web_search):
            try:
                factory()
            except Exception:  # noqa: BLE001 - factories already fall back; never crash startup
                logger.exception("Provider warm-up failed for %s", factory.__name__)

    asyncio.get_running_loop().run_in_executor(None, _load)
    yield


app = FastAPI(title="DocuTrust", description="Self-correcting RAG platform", lifespan=lifespan)

# Same-origin by default: the bundled UI is served by this app, so it needs
# no CORS at all. Other origins must be listed explicitly in CORS_ORIGINS.
if settings.cors_origin_list:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", ACCESS_KEY_HEADER],
    )

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


# --- Access key --------------------------------------------------------------
def _auth_required() -> bool:
    return bool(settings.docutrust_access_key)


def _key_ok(provided: str | None) -> bool:
    if not _auth_required():
        return True
    # Constant-time comparison so the key can't be guessed byte by byte from timing.
    return hmac.compare_digest((provided or "").encode(), settings.docutrust_access_key.encode())


_PUBLIC_API_PATHS = {"/api/health"}

# Applied to the UI and API responses. The interactive API docs (/docs,
# /redoc) load their own scripts from a CDN, so they're left out.
_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
)
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    path = request.url.path
    if (
        path.startswith("/api/")
        and path not in _PUBLIC_API_PATHS
        and request.method != "OPTIONS"
        and not _key_ok(request.headers.get(ACCESS_KEY_HEADER))
    ):
        response = JSONResponse(
            {"detail": "This DocuTrust server requires an access key.", "auth_required": True},
            status_code=401,
        )
    else:
        response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if not path.startswith(_DOCS_PATHS):
        response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


def _effective_providers() -> dict:
    """What is actually running, not just what was configured: a provider
    that failed to initialize (missing key, model download blocked, Ollama
    not running) falls back to its mock, and the UI must say so. Only reads
    providers that are already loaded, so a health check never triggers a
    model download."""
    def loaded(factory) -> bool:
        return factory.cache_info().currsize > 0

    retrieval = settings.docutrust_provider_mode
    if loaded(get_reranker):
        retrieval = "mock" if isinstance(get_reranker(), MockReranker) else "local"

    llm = settings.llm_provider
    if loaded(get_llm):
        llm = {"AnthropicLLM": "anthropic", "OllamaLLM": "ollama"}.get(type(get_llm()).__name__, "mock")

    web = settings.web_search_provider
    if loaded(get_web_search):
        web = "tavily" if get_web_search().name == "tavily" else "mock"

    return {
        "provider_mode": retrieval,
        "llm_provider": llm,
        "web_search_provider": web,
        "configured": {
            "provider_mode": settings.docutrust_provider_mode,
            "llm_provider": settings.llm_provider,
            "web_search_provider": settings.web_search_provider,
        },
    }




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
def health(request: Request):
    """Public liveness check. Configuration details are only included for
    callers that pass the access key (or when no key is configured)."""
    authorized = _key_ok(request.headers.get(ACCESS_KEY_HEADER))
    body = {"status": "ok", "auth_required": _auth_required(), "authorized": authorized}
    if authorized:
        body.update(_effective_providers())
        body["indexed_chunks"] = get_vector_store().document_count()
    return body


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
    try:
        return run_query(query)
    except LLMError as exc:
        logger.warning("LLM call failed: %s", exc.detail)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/trace/{run_id}")
def get_trace(run_id: str):
    trace = get_run_trace(run_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"No run found with id {run_id}")
    return trace


@app.get("/api/runs")
def get_recent_runs():
    return {"runs": list_recent_runs(limit=20)}


def _ws_origin_ok(websocket: WebSocket) -> bool:
    """Browsers don't apply CORS to WebSockets, so without this check any
    website the user visits could open a socket to a local DocuTrust and
    query their documents. Allow same-host pages, explicitly configured
    origins, and non-browser clients (which send no Origin header)."""
    origin = websocket.headers.get("origin")
    if not origin:
        return True
    if origin in settings.cors_origin_list:
        return True
    host = websocket.headers.get("host", "")
    return origin.split("://", 1)[-1] == host


@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    if not _ws_origin_ok(websocket):
        await websocket.close(code=1008)  # policy violation
        return
    await websocket.accept()
    try:
        if _auth_required():
            # First message must authenticate. Sent as a message rather than
            # a URL parameter so the key never lands in access logs.
            try:
                first = await asyncio.wait_for(websocket.receive_json(), timeout=10)
            except asyncio.TimeoutError:
                await websocket.close(code=4401)
                return
            if not (isinstance(first, dict) and first.get("type") == "auth" and _key_ok(first.get("key"))):
                await websocket.send_json({"type": "auth_error", "data": "Invalid or missing access key."})
                await websocket.close(code=4401)
                return
        await websocket.send_json({"type": "ready"})

        while True:
            payload = await websocket.receive_json()
            if isinstance(payload, dict) and payload.get("type") == "auth":
                continue  # harmless re-auth from a client that always sends it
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
            except LLMError as exc:
                logger.warning("LLM call failed: %s", exc.detail)
                await websocket.send_json({"type": "error", "data": str(exc)})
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
