"""
Query orchestration: invokes the compiled CRAG graph for a single question
and persists the resulting trace. Used by both the synchronous /query REST
endpoint and the /ws/query WebSocket endpoint (the latter additionally
streams each node transition as it happens -- see backend/main.py).

Before the graph runs, backend/graph/triage.py short-circuits inputs that
aren't document questions (greetings, empty input, no documents indexed).

Every result -- REST or WebSocket, triaged or not -- has the same shape,
built by _build_result():

  status   "verified"   answered from documents on the first retrieval
           "corrected"  answered from documents after query rewriting
           "web"        answer used web-search results (disclosed)
           "low_confidence"  only weak internal evidence was found; the answer says so
           "not_found"  documents don't cover the question; the system abstained
           "triaged"    not a document question (greeting, help, no documents...)
  sources  one entry per cited [n] marker in the answer, with n matching the
           marker so the UI can link "[2]" to "policy.pdf, page 4".
"""
from __future__ import annotations

import asyncio
import time
import uuid

from backend.db.trace_logger import save_run_trace
from backend.graph.build_graph import get_crag_graph
from backend.graph.state import initial_state
from backend.graph.triage import TriageResult, triage_query
from backend.ingestion.vector_store import get_vector_store

_SNIPPET_CHARS = 320


def _status(final_state: dict) -> str:
    if not final_state.get("citations"):
        return "not_found"
    if final_state.get("used_web_fallback"):
        return "web"
    if final_state.get("low_confidence"):
        return "low_confidence"
    if final_state.get("iteration_count", 0) > 0:
        return "corrected"
    return "verified"


def _sources(final_state: dict) -> list[dict]:
    """Maps each [n] marker to its source. n is the chunk's 1-based position
    in the exact context list given to the LLM (state["context_chunks"]),
    which is what the LLM's [n] markers refer to."""
    cited = set(final_state.get("citations", []))
    sources = []
    for n, chunk in enumerate(final_state.get("context_chunks", []), start=1):
        if chunk.chunk_id not in cited:
            continue
        is_web = chunk.document_id.startswith("web-search")
        text = " ".join(chunk.text.split())
        sources.append(
            {
                "n": n,
                "chunk_id": chunk.chunk_id,
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "snippet": text[:_SNIPPET_CHARS] + ("…" if len(text) > _SNIPPET_CHARS else ""),
                "score": round(float(chunk.score), 3),
                "is_web": is_web,
            }
        )
    return sources


def _build_result(run_id: str, query: str, final_state: dict, started: float) -> dict:
    return {
        "run_id": run_id,
        "query": query,
        "answer": final_state.get("final_answer", ""),
        "status": _status(final_state),
        "sources": _sources(final_state),
        "citations": final_state.get("citations", []),
        "used_web_fallback": final_state.get("used_web_fallback", False),
        "iteration_count": final_state.get("iteration_count", 0),
        "grade": final_state.get("grade", ""),
        "top_score": round(float(final_state.get("top_score", 0.0)), 4),
        "duration_ms": round((time.time() - started) * 1000),
        "trace": final_state.get("trace", []),
    }


def _triaged_result(run_id: str, query: str, triage: TriageResult, started: float) -> dict:
    return {
        "run_id": run_id,
        "query": query,
        "answer": triage.answer,
        "status": "triaged",
        "triage_kind": triage.kind,
        "sources": [],
        "citations": [],
        "used_web_fallback": False,
        "iteration_count": 0,
        "grade": "",
        "top_score": 0.0,
        "duration_ms": round((time.time() - started) * 1000),
        "trace": [{"node": "triage", "timestamp": time.time(), "kind": triage.kind}],
    }


def _triage(query: str) -> TriageResult | None:
    return triage_query(query, document_count=get_vector_store().document_count())


def _persist(run_id: str, query: str, final_state: dict) -> None:
    save_run_trace(
        run_id=run_id,
        original_query=query,
        final_answer=final_state.get("final_answer", ""),
        citations=final_state.get("citations", []),
        trace=final_state.get("trace", []),
        used_web_fallback=final_state.get("used_web_fallback", False),
        iteration_count=final_state.get("iteration_count", 0),
        grade=final_state.get("grade", ""),
    )


def run_query(query: str) -> dict:
    """Runs the full CRAG graph synchronously and returns + persists the result."""
    started = time.time()
    run_id = str(uuid.uuid4())

    triage = _triage(query)
    if triage is not None:
        return _triaged_result(run_id, query, triage, started)

    final_state = get_crag_graph().invoke(initial_state(run_id=run_id, query=query))
    _persist(run_id, query, final_state)
    return _build_result(run_id, query, final_state, started)


async def run_query_streaming(query: str, on_step):
    """Runs the CRAG graph, calling `on_step(event: dict)` after each node
    transition completes -- this is what powers the live trace stream over
    WebSocket. Uses LangGraph's `.astream()` so we get incremental state
    updates rather than only the final result."""
    started = time.time()
    run_id = str(uuid.uuid4())

    triage = await asyncio.to_thread(_triage, query)
    if triage is not None:
        result = _triaged_result(run_id, query, triage, started)
        await on_step({"type": "trace", "node": "triage", "data": result["trace"][0]})
        await on_step({"type": "final", "data": result})
        return

    await on_step({"type": "start", "data": {"run_id": run_id, "query": query}})

    state = initial_state(run_id=run_id, query=query)
    final_state = dict(state)
    seen_trace_len = 0

    async for step_output in get_crag_graph().astream(state):
        # step_output is {node_name: partial_state_dict} for whichever
        # node(s) just ran.
        for node_name, partial_state in step_output.items():
            final_state.update(partial_state)

            # Stream only the NEW trace entries since the last step, so the
            # frontend gets one event per node transition rather than the
            # whole accumulated trace list each time.
            trace = final_state.get("trace", [])
            new_entries = trace[seen_trace_len:]
            seen_trace_len = len(trace)

            for entry in new_entries:
                await on_step({"type": "trace", "node": node_name, "data": entry})

    # Synchronous Mongo write (and, on first use, a connection attempt with a
    # 2s timeout) -- run it off the event loop so it can't stall other
    # WebSocket clients.
    await asyncio.to_thread(_persist, run_id, query, final_state)

    await on_step({"type": "final", "data": _build_result(run_id, query, final_state, started)})
