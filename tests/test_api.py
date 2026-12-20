import sys
sys.path.insert(0, "/Users/tomthomas/Documents/rag-foundation/src")
import pytest
from fastapi.testclient import TestClient
from fastapi import UploadFile
from app.main import app
from crag import RuntimeContext, AnswerSentence, Citation, Answer

client = TestClient(app)

class FakeGraph:
    def __init__(self, result):
        self.result = result
        self.last_context = None
        self.last_state = None

    def invoke(self, state, context):
        self.last_context = context
        self.last_state = state
        return self.result

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"

@pytest.mark.parametrize("question, doc_id, expected_outcome", [
    ("What is the average number of prompt tokens for the Actual Match baseline in the RAG-MCP evaluation?", "2409.14924", {"outcome": "Refused","refused_by": "router", "path": ["router"], "answer": None})
],
ids=["test_refused"])
def test_refused_doc(question, doc_id, expected_outcome):
    app.state.graph = FakeGraph(result=expected_outcome)
    app.state.runtime_context = RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400)
    response = client.post("/ask", json={"question": question, "doc_id": doc_id})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == expected_outcome["answer"]
    assert data["refused_by"] == expected_outcome["refused_by"]
    assert data["refused"] == True
    assert data["path"] == expected_outcome["path"]
    assert isinstance(data["latency"], float)

@pytest.mark.parametrize("question, doc_id, expected_outcome", [
    ("What is the average number of prompt tokens for the Actual Match baseline in the RAG-MCP evaluation?", "2505.03275", {"outcome": "Answered", "refused_by": None, "path": ["retrieve", "grader", "generator"], "answer": Answer(sentences=[AnswerSentence(text="The average number of prompt tokens for the Actual Match baseline is 1646.00.", citations=[Citation(page_number=10, doc_id="2505.03275")])])})
],
ids=["test_allowed"])
def test_allowed_doc(question, doc_id, expected_outcome):
    app.state.graph = FakeGraph(result=expected_outcome)
    app.state.runtime_context = RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400)
    response = client.post("/ask", json={"question": question, "doc_id": doc_id})
    assert response.status_code == 200
    data = response.json()
    assert data["refused_by"] == expected_outcome["refused_by"]
    assert data["answer"] == [s.model_dump() for s in expected_outcome["answer"].sentences]
    assert data["refused"] == False
    assert data["path"] == expected_outcome["path"]
    assert isinstance(data["latency"], float)

@pytest.mark.parametrize("question, doc_id, expected_outcome", [
    ("What is the average number of prompt tokens for the Actual Match baseline in the RAG-MCP evaluation?", "2505.03275", {"outcome": "Answered", "refused_by": None, "path": ["retrieve", "grader", "generator"], "answer": Answer(sentences=[AnswerSentence(text="The average number of prompt tokens for the Actual Match baseline is 1646.00.", citations=[Citation(page_number=10, doc_id="2505.03275")])])}),
    ("What is the average LC and RAG score using contriever retriever for Gemini-1.5-Pro model?", None, {"outcome": "Refused","refused_by": "router", "path": ["router"], "answer": None})
],
ids=["with_doc_id", "without_doc_id"])
def test_doc_id(question, doc_id, expected_outcome):
    app.state.graph = FakeGraph(result=expected_outcome)
    app.state.runtime_context = RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400)
    response = client.post("/ask", json={"question": question, "doc_id": doc_id})
    assert response.status_code == 200
    data = response.json()
    assert app.state.graph.last_context["doc_id"] == doc_id
    assert app.state.graph.last_state["query"] == question

@pytest.mark.parametrize("json_param", [
    {"question": "", "doc_id": None},
    {"doc_id": None},
    {"question": "a"*1001, "doc_id": None}
],
ids=["empty_question", "missing_question", "too_long"])
def test_empty_question(json_param):
    app.state.graph = FakeGraph(result={"outcome": "Refused", "refused_by": "router", "path": ["router"], "answer": None})
    app.state.runtime_context = RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400)
    response = client.post("/ask", json=json_param)
    assert app.state.graph.last_context is None
    assert response.status_code == 422

@pytest.mark.parametrize("file, content, status, details", [
    ("2505.03275.docx", b"some bytes", 415, "Only PDF files are supported"),
    (".pdf", b"",400, "File is empty"),
    ("2409.14924.pdf", b"%PDF-" + b"0" * (10 * 1024 * 1024), 413, "File is too large"),
    ("abcd.pdf", b"%PDF-some bytes", 422, "Rename the file to follow the arXiv naming convention - 2301.12345.pdf")

],
ids=["415", "400", "413", "422"])
def test_ingest(file, content, status, details):
    response = client.post("/ingest", files={"file": (file, content, "application/octet-stream")})
    assert response.status_code == status
    assert response.json()["detail"] == details

FAKE_CHUNKS = ["chunk 1", "chunk 2", "chunk 3"]
FAKE_PDF = b"%PDF-1.4 fake"

def test_ingest_valid(monkeypatch):
    calls = []
    monkeypatch.setattr("app.main.build_chunk", lambda pdf_path, doc_id: (FAKE_CHUNKS, 7))
    monkeypatch.setattr("app.main.load_index", lambda chunks, doc_id: calls.append((chunks, doc_id)))
    response = client.post("/ingest", files={"file": ("2505.03275.pdf", FAKE_PDF, "application/pdf")})
    assert response.status_code == 200
    data = response.json()
    assert data["doc_id"] == "2505.03275"
    assert data["filename"] == "2505.03275.pdf"
    assert data["size_bytes"] == len(FAKE_PDF)
    assert data["page_count"] == 7
    assert data["chunk_count"] == 3
    assert calls == [(FAKE_CHUNKS, "2505.03275")]   # right doc_id and chunks reached the database step

def test_ingest_no_text(monkeypatch):
    calls = []
    monkeypatch.setattr("app.main.build_chunk", lambda pdf_path, doc_id: ([], 3))
    monkeypatch.setattr("app.main.load_index", lambda chunks, doc_id: calls.append(doc_id))
    response = client.post("/ingest", files={"file": ("2505.03275.pdf", FAKE_PDF, "application/pdf")})
    assert response.status_code == 422
    assert calls == []   # nothing written when no text was extracted