CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE chain_rag (
    chunk_id VARCHAR(255) PRIMARY KEY,
    text TEXT,
    run_name VARCHAR(20),
    section_tag VARCHAR(20),
    page_number SMALLINT,
    doc_id VARCHAR(255),
    vecembed VECTOR(768)
);
CREATE INDEX hnsw_rag ON chain_rag USING hnsw(vecembed vector_cosine_ops)
WITH (m=16, ef_construction=64);