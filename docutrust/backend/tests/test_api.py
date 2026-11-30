"""
API tests for the document library: listing reconciles the vector store
(what is searchable) with the metadata store (upload times), and the
library can be cleared in one call. Databases are isolated by conftest.py.
"""
import pytest
from fastapi.testclient import TestClient

from backend.db.document_store import save_document_metadata
from backend.ingestion.chunker import Chunk
from backend.ingestion.embedder import MockEmbedder
from backend.ingestion.vector_store import get_vector_store
from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


def _index(doc_id: str, name: str, pages: int = 1):
    chunks = [
        Chunk(chunk_id=f"{doc_id}-{p}", document_id=doc_id, document_name=name, page_number=p, text=f"text {p}", chunk_index=p)
        for p in range(1, pages + 1)
    ]
    get_vector_store().upsert_chunks(chunks, MockEmbedder().embed_documents([c.text for c in chunks]))


def test_library_flags_metadata_without_chunks_as_unsearchable(client):
    _index("live", "handbook.pdf", pages=2)
    save_document_metadata("live", "handbook.pdf", page_count=2, chunk_count=2)
    save_document_metadata("ghost", "sample.pdf", page_count=1, chunk_count=1)  # chunks never indexed

    docs = {d["document_id"]: d for d in client.get("/api/documents").json()["documents"]}

    assert docs["live"]["searchable"] is True and docs["live"]["chunk_count"] == 2
    assert docs["ghost"]["searchable"] is False and docs["ghost"]["chunk_count"] == 0


def test_library_shows_indexed_chunks_missing_metadata(client):
    _index("orphan", "policy.pdf", pages=3)

    docs = client.get("/api/documents").json()["documents"]

    assert docs == [
        {"document_id": "orphan", "filename": "policy.pdf", "chunk_count": 3, "page_count": 3,
         "uploaded_at": None, "searchable": True}
    ]


def test_clear_library_removes_everything(client):
    _index("a", "a.pdf")
    _index("b", "b.pdf")
    save_document_metadata("a", "a.pdf", 1, 1)
    save_document_metadata("ghost", "ghost.pdf", 1, 1)

    response = client.delete("/api/documents")

    assert response.json() == {"cleared": True, "removed_chunks": 2}
    assert client.get("/api/documents").json()["documents"] == []
    assert get_vector_store().document_count() == 0


def test_delete_single_document(client):
    _index("a", "a.pdf")
    _index("b", "b.pdf")
    save_document_metadata("a", "a.pdf", 1, 1)

    client.delete("/api/documents/a")

    ids = [d["document_id"] for d in client.get("/api/documents").json()["documents"]]
    assert ids == ["b"]


def test_upload_rejects_non_pdf_content(client):
    response = client.post("/api/upload", files={"file": ("fake.pdf", b"not really a pdf", "application/pdf")})
    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]


def test_query_greeting_is_answered_without_search(client):
    result = client.post("/api/query", json={"query": "hello"}).json()
    assert result["status"] == "triaged"
