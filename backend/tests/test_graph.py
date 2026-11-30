"""
Tests for the CRAG state machine: routing decisions, the iteration cap,
and end-to-end path verification using a real (temp, isolated) vector
store populated with known content.

These tests are the project's most important regression suite: they pin
down the exact behavior described in docs/ARCHITECTURE.md and answer the
interview question "what stops the correction loop from running forever?"
with an executable assertion, not just a comment.
"""
import shutil
import tempfile

import pytest

from backend.config import get_settings
from backend.graph.edges import route_after_grading
from backend.graph.state import initial_state

settings = get_settings()


# ---- Unit tests: routing logic in isolation (no graph execution needed) ----

def test_route_after_grading_correct_goes_to_generate():
    state = initial_state(run_id="r1", query="q")
    state["grade"] = "correct"
    state["iteration_count"] = 0
    assert route_after_grading(state) == "generate"


def test_route_after_grading_ambiguous_under_cap_goes_to_rewrite():
    state = initial_state(run_id="r1", query="q")
    state["grade"] = "ambiguous"
    state["iteration_count"] = 0
    assert route_after_grading(state) == "rewrite_query"


def test_route_after_grading_incorrect_under_cap_goes_to_rewrite():
    state = initial_state(run_id="r1", query="q")
    state["grade"] = "incorrect"
    state["iteration_count"] = settings.max_correction_iterations - 1
    assert route_after_grading(state) == "rewrite_query"


def test_route_after_grading_at_cap_escalates_to_web_fallback():
    """The single most important routing test in this suite: once
    iteration_count reaches MAX_CORRECTION_ITERATIONS, routing must
    escalate to web_fallback regardless of grade, never loop again. This
    is what guarantees the graph terminates."""
    state = initial_state(run_id="r1", query="q")
    state["grade"] = "ambiguous"
    state["iteration_count"] = settings.max_correction_iterations
    assert route_after_grading(state) == "web_fallback"


def test_route_after_grading_correct_skips_cap_entirely():
    """Even if iteration_count is already at/past the cap, a 'correct'
    grade should still go straight to generate -- the cap only governs the
    ambiguous/incorrect retry path, it should never block a successful
    grade from completing normally."""
    state = initial_state(run_id="r1", query="q")
    state["grade"] = "correct"
    state["iteration_count"] = settings.max_correction_iterations + 5
    assert route_after_grading(state) == "generate"


# ---- Integration tests: full graph execution against a real (temp) vector store ----

@pytest.fixture
def populated_graph(monkeypatch):
    """Builds a fresh CRAG graph wired to an isolated, temp-dir vector
    store populated with known content, so these tests don't depend on
    (or pollute) the project's default ./chroma_data store."""
    from backend.ingestion import vector_store as vs_module
    from backend.ingestion.chunker import chunk_pages
    from backend.ingestion.embedder import MockEmbedder
    from backend.ingestion.parser import PageText
    from backend.ingestion.vector_store import VectorStore
    from backend.graph.build_graph import build_crag_graph

    tmp_dir = tempfile.mkdtemp(prefix="docutrust_graph_test_")
    test_store = VectorStore(persist_dir=tmp_dir, collection_name="test_graph")
    monkeypatch.setattr(vs_module, "_store_singleton", test_store)

    pages = [
        PageText(
            page_number=1,
            text=(
                "Data Retention Policy. All customer transaction records must be "
                "retained for a minimum of seven years from the date of the "
                "transaction, in accordance with financial regulatory requirements."
            ),
        )
    ]
    chunks = chunk_pages(pages, document_id="doc-1", document_name="policy.pdf", chunk_size=400, chunk_overlap=40)

    embedder = MockEmbedder()
    vectors = embedder.embed_documents([c.text for c in chunks])
    test_store.upsert_chunks(chunks, vectors)

    graph = build_crag_graph()

    yield graph

    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_in_corpus_query_takes_direct_generate_path(populated_graph):
    state = initial_state(run_id="t1", query="How long must customer transaction records be retained?")
    result = populated_graph.invoke(state)

    assert result["grade"] == "correct"
    assert result["iteration_count"] == 0
    assert result["used_web_fallback"] is False
    assert len(result["final_answer"]) > 0
    assert "retrieve" in [t["node"] for t in result["trace"]]
    assert "generate" in [t["node"] for t in result["trace"]]
    assert "web_fallback" not in [t["node"] for t in result["trace"]]


def test_out_of_corpus_query_escalates_to_web_fallback(populated_graph):
    state = initial_state(run_id="t2", query="What is the boiling point of liquid nitrogen?")
    result = populated_graph.invoke(state)

    assert result["iteration_count"] >= 1
    trace_nodes = [t["node"] for t in result["trace"]]
    assert "web_fallback" in trace_nodes
    assert "corrective_generate" in trace_nodes
    # Web search is disabled in mock mode: it finds nothing, so the answer
    # must be an honest abstention -- not a "web-assisted" placeholder.
    assert result["used_web_fallback"] is False
    assert result["citations"] == []
    assert "don't have enough information" in result["final_answer"]


def test_correction_loop_never_exceeds_max_iterations(populated_graph):
    """End-to-end termination guarantee: regardless of how poor retrieval
    is, the graph must terminate within MAX_CORRECTION_ITERATIONS rewrite
    attempts before escalating -- this test would hang or fail if the
    iteration cap logic in backend/graph/edges.py were ever removed or
    broken."""
    state = initial_state(run_id="t3", query="completely unrelated nonsense query about astrophysics")
    result = populated_graph.invoke(state)

    assert result["iteration_count"] <= settings.max_correction_iterations
    rewrite_count = sum(1 for t in result["trace"] if t["node"] == "rewrite_query")
    assert rewrite_count <= settings.max_correction_iterations


def test_final_answer_always_populated(populated_graph):
    """Every path through the graph -- direct generate or corrective
    generate -- must leave final_answer non-empty. An empty final_answer
    reaching the API layer would be a silent failure."""
    for query in [
        "How long must customer transaction records be retained?",
        "What is the boiling point of liquid nitrogen?",
    ]:
        state = initial_state(run_id=f"t-{hash(query)}", query=query)
        result = populated_graph.invoke(state)
        assert result["final_answer"], f"Empty final_answer for query: {query}"


# ---- Per-chunk relevance filtering before generation ----

def _candidate(chunk_id: str, score: float):
    from backend.reranker.cross_encoder import RankedCandidate

    return RankedCandidate(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_name="policy.pdf",
        page_number=1,
        text=f"Text of {chunk_id}.",
        score=score,
    )


def test_generate_drops_chunks_below_ambiguous_threshold():
    """A 'correct' grade is decided by the top chunk alone; the other
    reranked candidates must still clear the ambiguous bar individually
    before they reach the LLM, or they get cited as evidence."""
    from backend.graph.nodes import generate_node

    state = initial_state(run_id="f1", query="retention period")
    state["grade"] = "correct"
    state["candidates"] = [
        _candidate("strong", settings.relevance_threshold_correct + 0.1),
        _candidate("noise", settings.relevance_threshold_ambiguous - 0.1),
    ]

    result = generate_node(state)

    assert result["citations"] == ["strong"]
    assert result["trace"][-1]["chunks_dropped"] == 1


def test_corrective_generate_filters_ambiguous_grade_per_chunk():
    from backend.graph.nodes import corrective_generate_node

    state = initial_state(run_id="f2", query="retention period")
    state["grade"] = "ambiguous"
    state["candidates"] = [
        _candidate("borderline", settings.relevance_threshold_ambiguous + 0.05),
        _candidate("noise", settings.relevance_threshold_ambiguous - 0.1),
    ]
    web = _candidate("web-1", 0.5)
    web.document_id = "web-search"
    state["web_results"] = [web]

    result = corrective_generate_node(state)

    assert "noise" not in result["citations"]
    assert result["trace"][-1]["internal_chunks_used"] == 1
    assert result["trace"][-1]["internal_chunks_dropped"] == 1


def test_corrective_generate_discloses_weak_internal_evidence():
    """Regression: "What is the maternity leave policy?" graded ambiguous
    against a device-policy chunk, exhausted its rewrites, and was then
    answered with that unrelated sentence as if it were the answer. Weak
    evidence on its own must be flagged and disclosed in the answer text."""
    from backend.graph.nodes import corrective_generate_node

    state = initial_state(run_id="f3", query="maternity leave policy")
    state["grade"] = "ambiguous"
    state["candidates"] = [_candidate("device-policy", settings.relevance_threshold_ambiguous + 0.05)]
    state["web_results"] = []

    result = corrective_generate_node(state)

    assert result["low_confidence"] is True
    assert result["final_answer"].startswith("I couldn't find a definitive answer")


def test_provider_factories_return_cached_instances():
    """Real providers load model weights on construction; building one per
    request reloads a ~568M-param reranker on every query."""
    from backend.graph.web_search import get_web_search
    from backend.ingestion.embedder import get_embedder
    from backend.llm.provider import get_llm
    from backend.reranker.cross_encoder import get_reranker

    for factory in (get_embedder, get_reranker, get_llm, get_web_search):
        assert factory() is factory()


# ---- Stalled rewrites, triage, and result payload ----

def test_stalled_rewrite_skips_pointless_retry(populated_graph, monkeypatch):
    """A rewrite that returns the same query would retrieve the same chunks
    and get the same grade -- the graph must escalate instead of looping."""
    from backend.llm.provider import MockLLM

    monkeypatch.setattr(MockLLM, "rewrite_query", lambda self, q, reason: q)
    state = initial_state(run_id="t-stall", query="zzz qqq")
    result = populated_graph.invoke(state)

    nodes = [t["node"] for t in result["trace"]]
    assert nodes.count("retrieve") == 1
    assert nodes.count("rewrite_query") == 1
    assert result["trace"][nodes.index("rewrite_query")]["stalled"] is True
    assert "web_fallback" in nodes


@pytest.mark.parametrize("query", ["hi", "Hello!", "hey there", "thanks", "help", "   ", "???"])
def test_triage_short_circuits_non_questions(query):
    from backend.graph.triage import triage_query

    assert triage_query(query, document_count=10) is not None


@pytest.mark.parametrize(
    "query",
    ["How long are records kept?", "retention", "hi, how long are records kept?", "Who approves data access"],
)
def test_triage_lets_real_questions_through(query):
    from backend.graph.triage import triage_query

    assert triage_query(query, document_count=10) is None


def test_triage_asks_for_upload_when_library_empty():
    from backend.graph.triage import triage_query

    result = triage_query("How long are records kept?", document_count=0)
    assert result is not None and result.kind == "no_documents"


def test_run_query_greeting_never_touches_the_graph(monkeypatch):
    from backend.graph import query_service

    monkeypatch.setattr(query_service, "get_crag_graph", lambda: pytest.fail("graph must not run"))
    result = query_service.run_query("hi")
    assert result["status"] == "triaged"
    assert result["sources"] == []


def test_run_query_sources_match_answer_markers(populated_graph, monkeypatch):
    """Every [n] in the answer must have a source entry with the same n, so
    the UI can link markers to document + page."""
    import re

    from backend.graph import query_service

    monkeypatch.setattr(query_service, "get_crag_graph", lambda: populated_graph)
    result = query_service.run_query("How long must customer transaction records be retained?")

    assert result["status"] == "verified"
    markers = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    assert markers == {s["n"] for s in result["sources"]}
    assert all(s["document_name"] == "policy.pdf" and s["page_number"] == 1 for s in result["sources"])
