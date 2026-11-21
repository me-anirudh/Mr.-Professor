"""FastAPI application (ARCHITECTURE §12), versioned under `/api/v1`.

    uvicorn rag_papers.api.app:app            # RAG_LLM=anthropic (default) | extractive | none

Endpoints (OpenAPI at /docs):
- `GET  /api/v1/health`: database, active embedding set, BM25 index, LLM readiness;
- `POST /api/v1/ask`: ask a question (any task; optional `conversation_id`);
- `POST /api/v1/search`: retrieval only: ranked passages with provenance and stage traces;
- `POST /api/v1/papers/{arxiv_id}/summary`: summarise one paper;
- `POST /api/v1/compare`: compare papers;
- `POST /api/v1/conversations`, `GET /api/v1/conversations/{id}`,
  `POST /api/v1/conversations/{id}/messages`: conversations and their history;
- `GET  /api/v1/chunks/{chunk_id}`: a citable passage with pages, section, paper version;
- `GET  /api/v1/messages/{message_id}/citations`: stored citations of an answer;
- `GET  /api/v1/documents`, `GET /api/v1/documents/{arxiv_id}`: papers and metadata.
All answer endpoints call the same `ResearchAssistant.ask`. Responses are JSON (no
streaming in this phase: streamed citations could not be tested without credentials).
Errors are RFC 9457 problem-details JSON. One database connection serves the process; a
lock serialises the (CPU-bound) retrieval and generation work. Logs record method, path,
status and latency with a request id, never request or response bodies.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_papers.api.models import (
    AskIn,
    CompareIn,
    ConversationCreated,
    ConversationIn,
    MessageIn,
    SearchIn,
    SummaryIn,
)
from rag_papers.generation.evidence import build_evidence
from rag_papers.generation.orchestrator import InputError, ResearchAssistant, evidence_out
from rag_papers.generation.schema import AnswerOut

log = logging.getLogger("rag_papers.api")
NOT_FOUND_CODES = {"unknown_paper", "unknown_conversation"}


@dataclass
class Services:
    conn: object
    pipeline: object
    assistant: ResearchAssistant
    lock: threading.Lock
    llm_mode: str


def build_services(llm_mode: str | None = None) -> Services:
    """Production wiring from `.env` / environment (DATABASE_URL, DATA_DIR, GENERATION_*)."""
    from rag_papers.config import REPO_ROOT, load_service_settings, load_settings
    from rag_papers.db.connection import connect
    from rag_papers.generation.llm import AnthropicLLM, ExtractiveLLM
    from rag_papers.generation.orchestrator import GenerationConfig
    from rag_papers.retrieval.pipeline import RetrievalPipeline

    settings, svc = load_settings(), load_service_settings()
    conn = connect(svc.database_url)
    conn.autocommit = True
    pipe = RetrievalPipeline(conn, cache_root=settings.data_dir / "retrieval" / "bm25")
    pipe.warm_up()
    mode = (llm_mode or os.environ.get("RAG_LLM") or "anthropic").strip().lower()
    if mode == "anthropic":
        llm = AnthropicLLM(svc.generation_model, repo_root=REPO_ROOT)
    elif mode == "extractive":
        llm = ExtractiveLLM()
    elif mode == "none":
        llm = None
    else:
        raise ValueError("RAG_LLM must be anthropic, extractive or none")
    cfg = GenerationConfig(
        model=svc.generation_model,
        effort=svc.generation_effort,
        context_tokens=svc.retrieval.context_token_budget,
    )
    return Services(conn, pipe, ResearchAssistant(conn, pipe, llm, cfg), threading.Lock(), mode)


def problem(status: int, title: str, detail: str = "", code: str | None = None) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail}
    if code:
        body["code"] = code
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


def create_app(services: Services | None = None, factory=build_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or factory()
        yield
        if services is None:
            app.state.services.conn.close()

    app = FastAPI(
        title="Research Papers RAG API",
        version="1.0.0",
        description="Grounded question answering over the AI-safety paper corpus, with "
        "citations validated against stored passages.",
        lifespan=lifespan,
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log.info(
            "request id=%s %s %s status=%d ms=%.1f",
            rid,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - t0) * 1000,
        )
        return response

    @app.exception_handler(InputError)
    async def _input_error(_request, exc: InputError):
        status = 404 if exc.code in NOT_FOUND_CODES else 422
        return problem(status, "Invalid request", str(exc), exc.code)

    @app.exception_handler(RequestValidationError)
    async def _validation(_request, exc: RequestValidationError):
        detail = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()
        )
        return problem(422, "Request validation failed", detail[:1000], "validation_error")

    @app.exception_handler(HTTPException)
    async def _http(_request, exc: HTTPException):
        return problem(exc.status_code, str(exc.detail), "", None)

    @app.exception_handler(Exception)
    async def _unhandled(_request, exc: Exception):
        log.error("unhandled error type=%s", type(exc).__name__)
        return problem(500, "Internal error", "the request could not be completed", "internal")

    def _ask(s: Services, question, task, paper_ids, filters, conversation_id) -> AnswerOut:
        with s.lock:
            return s.assistant.ask(
                question,
                task=task,
                paper_ids=tuple(paper_ids),
                filters=filters.to_filters() if filters else None,
                conversation_id=conversation_id,
            )

    # -- endpoints -------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health(request: Request) -> dict:
        s = svc(request)
        out: dict = {"status": "ok", "llm_mode": s.llm_mode}
        with s.lock:
            try:
                s.conn.execute("SELECT 1").fetchone()
                row = s.conn.execute(
                    "SELECT id, model_name, dimensions FROM embedding_sets WHERE status = 'active'"
                ).fetchone()
                out["database"] = "ok"
                out["embedding_set"] = (
                    {"id": row[0], "model": row[1], "dimensions": row[2]} if row else None
                )
                if row is None:
                    out["status"] = "degraded"
            except Exception as e:  # noqa: BLE001  (reported, not raised)
                out.update(status="down", database=f"error: {type(e).__name__}")
        bm = s.pipeline._bm25_index
        out["bm25_index"] = {"chunks": len(bm.ids)} if bm is not None else None
        llm = s.assistant.llm
        available = llm is not None and (getattr(llm, "available", lambda: True)())
        out["llm"] = {"name": getattr(llm, "name", None), "available": available}
        if not available and out["status"] == "ok":
            out["status"] = "degraded"  # retrieval works; answers return status 'error'
        return out

    @app.post("/api/v1/ask", response_model=AnswerOut)
    def ask(body: AskIn, request: Request):
        return _ask(
            svc(request),
            body.question,
            body.task,
            body.paper_ids,
            body.filters,
            body.conversation_id,
        )

    @app.post("/api/v1/papers/{arxiv_id}/summary", response_model=AnswerOut)
    def summary(arxiv_id: str, body: SummaryIn, request: Request):
        return _ask(svc(request), body.question, "summary", [arxiv_id], None, body.conversation_id)

    @app.post("/api/v1/compare", response_model=AnswerOut)
    def compare(body: CompareIn, request: Request):
        return _ask(
            svc(request), body.question, "comparison", body.paper_ids, None, body.conversation_id
        )

    @app.post("/api/v1/conversations", response_model=ConversationCreated, status_code=201)
    def create_conversation(request: Request, body: ConversationIn | None = None):
        s = svc(request)
        with s.lock:
            return ConversationCreated(id=s.assistant.store.create(body.title if body else None))

    @app.get("/api/v1/conversations/{conversation_id}")
    def get_conversation(conversation_id: str, request: Request) -> dict:
        s = svc(request)
        with s.lock:
            conv = (
                s.assistant.store.get(conversation_id)
                if s.assistant.store.exists(conversation_id)
                else None
            )
        if conv is None:
            raise HTTPException(404, "Conversation not found")
        return conv

    @app.post("/api/v1/conversations/{conversation_id}/messages", response_model=AnswerOut)
    def post_message(conversation_id: str, body: MessageIn, request: Request):
        return _ask(
            svc(request), body.question, body.task, body.paper_ids, body.filters, conversation_id
        )

    @app.post("/api/v1/search")
    def search(body: SearchIn, request: Request) -> dict:
        s = svc(request)
        overrides = {
            "k": body.k,
            "retrievers": tuple(body.retrievers) if body.retrievers else None,
            "fusion": None if not body.retrievers or len(body.retrievers) > 1 else "none",
            "max_per_paper": body.max_per_paper,
            "context": body.context,
        }
        with s.lock:
            res = s.pipeline.search(
                body.question, body.filters.to_filters() if body.filters else None, **overrides
            )
            ev = build_evidence(s.conn, res.candidates, max_tokens=10**9)
        return {
            "question": res.query.text,
            "intent": res.query.intent,
            "insufficient": res.insufficient,
            "diagnostics": res.diagnostics,
            "timings_ms": res.timings_ms,
            "results": [
                {
                    **c.provenance(),
                    "final_rank": c.final_rank,
                    "year": c.year,
                    "authors": list(c.authors),
                    "ranks": c.ranks,
                    "scores": c.scores,
                    "duplicates": c.duplicates,
                }
                for c in res.candidates
            ],
            "evidence": [evidence_out(e).model_dump() for e in ev],
        }

    @app.get("/api/v1/chunks/{chunk_id}")
    def get_chunk(chunk_id: int, request: Request) -> dict:
        s = svc(request)
        with s.lock:
            row = s.conn.execute(
                "SELECT c.id, c.arxiv_id, c.file_sha256, c.section_path, c.chunk_type,"
                " c.page_start, c.page_end, c.text, c.parent_chunk_id, f.ingested_version,"
                " f.is_active, c.metadata -> 'block_ordinals'"
                " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256"
                " WHERE c.id = %s",
                (chunk_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Chunk not found")
            meta = _paper_meta(s.conn, [row[1]]).get(row[1], {})
            pages = []
            if row[11]:
                pages = sorted(
                    {
                        r[0]
                        for r in s.conn.execute(
                            "SELECT page_number FROM blocks WHERE file_sha256 = %s"
                            " AND doc_ordinal = ANY(%s)",
                            (row[2], list(row[11])),
                        )
                    }
                )
        return {
            "chunk_id": row[0],
            "arxiv_id": row[1],
            "file_sha256": row[2],
            "version": row[9],
            "active_file": row[10],
            "section": row[3],
            "chunk_type": row[4],
            "page_start": row[5],
            "page_end": row[6],
            "block_pages": pages,
            "text": row[7],
            "parent_chunk_id": row[8],
            "title": meta.get("title"),
            "authors": meta.get("authors") or [],
            "year": meta.get("year"),
            "doi": meta.get("doi"),
            "source_id": f"arxiv:{row[1]}{f'v{row[9]}' if row[9] else ''}#chunk={row[0]}",
        }

    @app.get("/api/v1/messages/{message_id}/citations")
    def message_citations(message_id: int, request: Request) -> dict:
        s = svc(request)
        with s.lock:
            rows = s.conn.execute(
                "SELECT ordinal, chunk_id, source_id, cited_text, verified, verification"
                " FROM answer_citations WHERE message_id = %s ORDER BY ordinal",
                (message_id,),
            ).fetchall()
            exists = s.conn.execute(
                "SELECT 1 FROM messages WHERE id = %s AND role = 'assistant'", (message_id,)
            ).fetchone()
        if not exists:
            raise HTTPException(404, "Answer not found")
        return {
            "message_id": message_id,
            "citations": [
                dict(
                    zip(
                        (
                            "ordinal",
                            "chunk_id",
                            "source_id",
                            "cited_text",
                            "verified",
                            "verification",
                        ),
                        r,
                        strict=True,
                    )
                )
                for r in rows
            ],
        }

    @app.get("/api/v1/documents")
    def documents(
        request: Request,
        q: str | None = Query(None, max_length=200),
        year: int | None = None,
        category: str | None = Query(None, max_length=50),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict:
        s = svc(request)
        with s.lock:
            ids = [
                r[0]
                for r in s.conn.execute(
                    "SELECT d.arxiv_id FROM documents d"
                    " WHERE EXISTS (SELECT 1 FROM document_files f WHERE f.arxiv_id = d.arxiv_id"
                    " AND f.is_active) ORDER BY d.arxiv_id"
                )
            ]
            meta = _paper_meta(s.conn, ids)
        items = []
        for aid in ids:
            m = meta.get(aid, {})
            if q and q.lower() not in (m.get("title") or "").lower():
                continue
            if year and m.get("year") != year:
                continue
            if category and category not in (m.get("categories") or []):
                continue
            items.append({"arxiv_id": aid, **m})
        return {"total": len(items), "items": items[offset : offset + limit]}

    @app.get("/api/v1/documents/{arxiv_id}")
    def document(arxiv_id: str, request: Request) -> dict:
        s = svc(request)
        with s.lock:
            files = s.conn.execute(
                "SELECT sha256, ingested_version, page_count, is_active FROM document_files"
                " WHERE arxiv_id = %s ORDER BY is_active DESC",
                (arxiv_id,),
            ).fetchall()
            if not files:
                raise HTTPException(404, "Paper not found")
            meta = _paper_meta(s.conn, [arxiv_id], full=True).get(arxiv_id, {})
            active = next((f for f in files if f[3]), None)
            sections = (
                s.conn.execute(
                    "SELECT ordinal, heading, section_type, page_start, page_end FROM sections"
                    " WHERE file_sha256 = %s ORDER BY ordinal",
                    (active[0],),
                ).fetchall()
                if active
                else []
            )
        return {
            "arxiv_id": arxiv_id,
            "metadata": meta,
            "files": [
                {"sha256": f[0], "version": f[1], "page_count": f[2], "active": f[3]} for f in files
            ],
            "sections": [
                dict(zip(("ordinal", "heading", "type", "page_start", "page_end"), r, strict=True))
                for r in sections
            ],
        }

    return app


def _paper_meta(conn, ids: list[str], full: bool = False) -> dict[str, dict]:
    fields = None if full else ["title", "authors", "year", "doi", "categories"]
    sql = "SELECT arxiv_id, field, value FROM document_metadata_resolved WHERE arxiv_id = ANY(%s)"
    params: list = [ids]
    if fields:
        sql += " AND field = ANY(%s)"
        params.append(fields)
    out: dict[str, dict] = {}
    for aid, fld, val in conn.execute(sql, params):
        out.setdefault(aid, {})[fld] = val
    return out


def __getattr__(name: str):  # `uvicorn rag_papers.api.app:app` builds the real app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
