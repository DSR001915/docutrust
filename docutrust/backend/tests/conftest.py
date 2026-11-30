"""
Shared test fixtures.

Every test runs against in-memory metadata/trace stores, never the real
MongoDB. Without this, any test that ingests a PDF or runs a query wrote
straight into the developer's `docutrust` database: the ingestion
idempotency test alone added a new "sample.pdf" to the real library on
every run (reportlab stamps each generated PDF with the current time, so
each run's content hash -- and document_id -- was new).
"""
import pytest

from backend.db import document_store, mongo_client, trace_logger


@pytest.fixture(autouse=True)
def isolate_databases(monkeypatch, tmp_path):
    from backend.ingestion import vector_store

    # Fresh, empty Chroma store per test (tests that need content, like
    # test_graph.py's populated_graph, override this with their own).
    monkeypatch.setattr(
        vector_store,
        "_store_singleton",
        vector_store.VectorStore(persist_dir=str(tmp_path / "chroma"), collection_name="test_isolated"),
    )
    monkeypatch.setattr(mongo_client, "_connection_attempted", True)
    monkeypatch.setattr(mongo_client, "_db", None)
    monkeypatch.setattr(document_store, "_memory_store", document_store.InMemoryDocumentStore())
    monkeypatch.setattr(trace_logger, "_memory_store", trace_logger.InMemoryTraceStore())
    yield
