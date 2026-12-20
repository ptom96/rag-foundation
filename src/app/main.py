from fastapi import FastAPI, Request, HTTPException, UploadFile
import re
from app.schemas import AskRequest, AskResponse, IngestResponse
from crag import build_graph, RuntimeContext
from contextlib import asynccontextmanager
import time
from pathlib import Path
import tempfile
from langchain_core.documents import Document
from utils import load_pages, load_index, get_text_splitter, split_sections, clean_section, build_chunk

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build_graph().compile()
    app.state.runtime_context = RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400)
    yield

app = FastAPI(title="RAG for RAG", lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request):
    context = request.app.state.runtime_context | {"doc_id": req.doc_id}
    state = {"query":req.question, "search_query": req.question,"refused_by": None, "retries":0, "citation_check": None, "rewrite_status":None}
    start_time = time.perf_counter()
    result = request.app.state.graph.invoke(state, context=context)
    end_time = time.perf_counter()
    latency = end_time - start_time
    if result["outcome"] == "Refused":
        return AskResponse(
            answer=None,
            refused=True,
            refused_by=result["refused_by"],
            path=result["path"],
            latency=latency
        )
    return AskResponse(
        answer=result["answer"].sentences,
        refused=False,
        refused_by=result["refused_by"],
        path=result["path"],
        latency=latency
    )

@app.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile):
    docs = []
    if not file.filename:
        raise HTTPException(status_code=400, detail="File must have a filename")
    file_path = Path(file.filename)
    ARXIV_NEW_RE = re.compile(r"^\d{2}(0[1-9]|1[0-2])\.\d{4,5}(v\d+)?$")
    size_bytes = file.size
    if size_bytes is None:
        file.file.seek(0, 2)
        size_bytes = file.file.tell()
        file.file.seek(0)
    if size_bytes == 0:
        raise HTTPException(status_code=400, detail="File is empty")
    is_pdf = file.file.read(5) == b"%PDF-" and file_path.suffix.lower() == ".pdf"
    file.file.seek(0)
    doc_id = file_path.stem
    is_arxiv = bool(ARXIV_NEW_RE.match(file_path.stem))
    if not is_pdf:
        raise HTTPException(status_code=415, detail="Only PDF files are supported")
    if not is_arxiv:
        raise HTTPException(status_code=422, detail="Rename the file to follow the arXiv naming convention - 2301.12345.pdf")
    if size_bytes >= 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File is too large")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with open(tmp_dir / file_path.name, "wb") as f:
            f.write(file.file.read())
        texts, page_count = build_chunk(tmp_dir / file_path.name, doc_id)
        if len(texts) == 0:
            raise HTTPException(status_code=422, detail="No text could be extracted from this PDF")
        load_index(texts, doc_id)       
        chunk_count = len(texts)
    return IngestResponse(
        filename=file_path.name,
        doc_id=doc_id,
        size_bytes=size_bytes,
        page_count=page_count,
        chunk_count=chunk_count
    )
