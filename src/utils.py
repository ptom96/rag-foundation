import pandas as pd
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import Literal
from ollama import chat
import pymupdf
import os
import re
import numpy as np
import json
from langchain_community.document_loaders import PyMuPDFLoader
import psycopg
import os
import json
import numpy as np
from pgvector.psycopg import register_vector
from crag import Chunk, RetrievedChunk, Citation, AnswerSentence, Answer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_DB

conn = psycopg.connect(dbname=POSTGRES_DB, user=POSTGRES_USER, host=POSTGRES_HOST, password=POSTGRES_PASSWORD, autocommit = True, port=POSTGRES_PORT)
register_vector(conn)
model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")

def get_text_splitter():
    return RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=75)

def is_appendix_heading(lines: list[str], i: int) -> bool:
    s = lines[i].strip()
    if s.lower() == "appendix":
        return True
    if s == "A":
        for nxt in lines[i + 1:]:
            nxt = nxt.strip()
            if nxt:                      # first non-empty line after the "A"
                return nxt[0].isupper()
    return False

def load_pages(path: str) -> list[str]:
    """Returns list of pages from the given file path.
    
    Args:
        path (str): The file path to each paper.
    
    The page number of item i is i + 1 (pages are numbered from 1, matching the PDF page index).
    Returns:
        list: A list of Document objects.
    
    """
    loader = PyMuPDFLoader(path)
    docs = loader.load()
    doc_id = Path(path).stem
    pages = []
    for page in docs:
        page.metadata["doc_id"] = doc_id
        page.metadata["page_number"] = page.metadata["page"] + 1
        pages.append(page)
    return docs

def split_sections(pages: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Returns a dictionary containing section and section pages.
        
        Args:
            pages (list[str]): list of pages from the document.

        Definition:
            A section is defined as a part of the document that starts with a section heading and ends before the next section heading.
            If no heading, then the section is by default content for the text.
            If reference is in middle of page, text after the reference is considered part of the reference section.
        
        Returns:
            dict: A dictionary containing section and section pages, where the key is the section name and the value is a list of tuples containing the page number and the text on that page.
        
        """
    sections = {
        "Content": [],
        "References": [],
        "Appendix": []
    }
    ref_found = False
    appendix_found = False
    for page_num, page in enumerate(pages, start=1):
        ref_text = ""
        appendix_text = ""
        content = ""
        lines = page.split("\n")
        for i, line in enumerate(lines):
            if ref_found and not is_appendix_heading(lines, i):
                ref_text += line + "\n"
            elif appendix_found and line.strip().lower() != "references":
                appendix_text += line + "\n"
            elif line.strip().lower() == "references":
                if appendix_found:
                    appendix_found = False
                ref_found = True
                ref_text += line + "\n"
            elif is_appendix_heading(lines, i) and ref_found:
                if ref_found:
                    ref_found = False
                appendix_found = True
                appendix_text += line + "\n"
            else:
                content += line + "\n"
        if content != "":
            sections["Content"].append((page_num, content))
        if ref_text != "":
            sections["References"].append((page_num, ref_text))
        if appendix_text != "":
            sections["Appendix"].append((page_num, appendix_text))
    return sections

def clean_section(section: list[tuple[int, str]]) -> list[tuple[int, list[str]]]:
    """Cleans a section by removing any empty text entries/removing unwanted new line strings between sentences 
        or removing emtpy lines or removing unwanted data (for eg: lines with only digits or removing roman letters etc.).

        Args:
            section (list[tuple[int, str]]): A list of tuples containing the page number and the text on that page.

        Returns:
            list[tuple[int, list[str]]]: A cleaned list of tuples containing the page number and a list of paragraphs on that page.

    """

    cleaned_section = []
    roman_numeral = re.compile(
        r"(?i)M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})"
    )
    for page_number, text in section:
        sentences = []
        page_text = ""
        text = text.split("arXiv Template\nA PREPRINT\n")[-1]
        lines = text.split("\n")
        non_empty = [i for i, l in enumerate(lines) if l.strip()]
        if non_empty:
            first, last = non_empty[0], non_empty[-1]
        else:
            first, last = 0, len(lines) - 1
        for i, line in enumerate(lines):
            line = line.strip()
            line = line.replace("\x00", "").replace("\x01", "")
            if i == first and (line.isdigit() or line.startswith("Published as a conference paper at")):
                continue
            if i == last and line.isdigit():
                continue
            page_text += line + "\n"
        paragraph = re.split(r"(?<=\.)\n", page_text)
        for sentence in paragraph:
            sentence = sentence.strip()
            sentence = sentence.replace("-\n", "")
            idx = sentence.find("\n")
            if idx != -1:
                sentence = sentence.replace("\n", " ")
            if (sentence.isdigit() or sentence.isspace() or not sentence.strip() or sentence.startswith(("arXiv","Preprint","URL","org","doi")) or ("arXiv" in sentence) or (roman_numeral.fullmatch(sentence)) or (sentence.isalpha() and len(sentence) ==1)) and (len(sentence) < 50):
                continue
            sentences.append(sentence)
        if sentences:
            cleaned_section.append((page_number, sentences))
    return cleaned_section

def build_chunk(pdf_path, doc_id):
    docs = []
    pages = load_pages(str(pdf_path))
    sections = split_sections([p.page_content for p in pages])
    for section_name, section_pages in sections.items():
        cleaned_section = clean_section(section_pages)
        for i in range(len(cleaned_section)):
            page_number, texts = cleaned_section[i]
            text = "\n\n".join(texts)
            doc = Document(
                page_content=text,
                metadata={"doc_id": doc_id, "page_number": page_number, "section_tag": section_name},
            )
            docs.append(doc)
    text_splitter = get_text_splitter()
    texts = text_splitter.split_documents(docs)
    page_count = len(pages)

    return texts, page_count
def load_index(documents: list[Document], doc_id_temp: str):
    embed_texts = []
    metadatas = []
    rows=[]
    counter = 0
    section_temp = None
    doc_id_temp = None
    batch_sz = 100
    run_name = "chain_rag_actual"
    for doc in documents:
        if not section_temp and not doc_id_temp:
            section_temp = doc.metadata.get("section_tag")
            doc_id_temp = doc.metadata.get("doc_id")
        content_text = doc.page_content
        embedding_text = "search_document: " + content_text
        embed_texts.append(embedding_text)
        if doc.metadata.get("section_tag") != section_temp or doc.metadata.get("doc_id") != doc_id_temp:
            counter = 0
            section_temp = doc.metadata.get("section_tag")
            doc_id_temp = doc.metadata.get("doc_id")
        metadatas.append(
            {"chunk_id": doc.metadata.get("doc_id")+f"_{doc.metadata.get("section_tag")}_{counter:04d}",
            "text": content_text,
            "doc_id": doc.metadata.get("doc_id"),
            "page_number": doc.metadata.get("page_number"),
            "section_tag": doc.metadata.get("section_tag")}
        )
        counter += 1
    embeddings = model.encode(embed_texts, 
                    normalize_embeddings=True, 
                    batch_size=16,
                    show_progress_bar=True)
    sql_insert = "INSERT INTO chain_rag (chunk_id, run_name, vecembed, text, section_tag, page_number, doc_id) VALUES (%s, %s, %s, %s, %s, %s, %s)"
    if len(embeddings) != len(metadatas):
        raise ValueError("Vector and metadata lengths do not match")
    if len(embeddings[0]) != 768:
        raise ValueError(f"Embedding at index 0 does not have the expected length of 768")
    # Connect to an existing database
    with psycopg.connect(dbname=POSTGRES_DB, user=POSTGRES_USER, host=POSTGRES_HOST, password=POSTGRES_PASSWORD, port=POSTGRES_PORT) as conn:
        register_vector(conn)
        # Open a cursor to perform database operations
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chain_rag WHERE doc_id = %s", (doc_id_temp,))
            for idx in range(len(embeddings)):
                # Pass data to fill a query placeholders and let Psycopg perform
                # the correct conversion (no SQL injections!)
                # metadatas[idx]["text"] = metadatas[idx]["text"].replace("\x00", "").replace("\x01", "")
                rows.append((metadatas[idx]["chunk_id"], run_name, embeddings[idx], metadatas[idx]["text"].replace("\x00", "").replace("\x01", ""), metadatas[idx]["section_tag"], metadatas[idx]["page_number"], metadatas[idx]["doc_id"]))
                if len(rows) >= batch_sz:
                    # print(rows)
                    cur.executemany(
                        sql_insert,
                        rows
                    )
                    rows.clear()
            # Insert any remaining rows
            if rows:
                cur.executemany(
                    sql_insert,
                    rows
                )
                rows.clear()
            cur.execute("SELECT count(*) FROM chain_rag")
            print("Total rows inserted:", cur.fetchone())
            cur.execute("SELECT section_tag, count(*) FROM chain_rag GROUP BY section_tag")
            print("Rows per section tag:", cur.fetchall())

            # Make the changes to the database persistent
            conn.commit()

def retrievepg(query: str, top_k: int, section_tag: str, use_index: bool, debug: bool, doc_id: str | None = None, ef_search: int | None = None):
    """
    Retrieves chunks from the PostgreSQL database based on the query embedding and section tag.

        Args:
            query (str): The query string to search for.
            top_k (int): The number of top results to return.
            section_tag (str): The section tag to consider for similarity.
            use_index (bool): Whether to set the index for the query.
            doc_id (str | None, optional): The document ID to filter the results by. Defaults to None.
            ef_search (int | None, optional): The ef_search parameter for the query. Defaults to None.
        Returns:
            list[RetrievedChunk]: A list of RetrievedChunk objects representing the top_k most similar chunks.
    """
    retrievedpg_chunks = []
    embed_text = "search_query: " + query
    embed_vector = model.encode([embed_text], normalize_embeddings=True)[0]
    with conn.cursor() as cur:
        if use_index:
            cur.execute("SET enable_seqscan = off;")
            cur.execute("SET enable_indexscan = on;")
        else:
            cur.execute("SET enable_indexscan = off;")
            cur.execute("SET enable_seqscan = on;")
        if ef_search is not None:
            cur.execute(f"SET hnsw.ef_search = {int(ef_search)};")
        else:
            cur.execute("RESET hnsw.ef_search;")
        if doc_id is not None:
            cur.execute(
                "SELECT vecembed <=> %s AS distance, chunk_id, run_name, text, section_tag, page_number, doc_id FROM chain_rag WHERE section_tag = %s AND doc_id = %s ORDER BY vecembed <=> %s LIMIT %s",
                (embed_vector, section_tag, doc_id, embed_vector, top_k)
            )
        else:
            cur.execute(
                "SELECT vecembed <=> %s AS distance, chunk_id, run_name, text, section_tag, page_number, doc_id FROM chain_rag WHERE section_tag = %s ORDER BY vecembed <=> %s LIMIT %s",
                (embed_vector, section_tag, embed_vector, top_k)
            )
        if debug:
            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS) SELECT vecembed <=> %s AS distance, chunk_id, run_name, text, section_tag, page_number, doc_id FROM chain_rag WHERE section_tag = %s AND doc_id = %s ORDER BY vecembed <=> %s LIMIT %s",
                (embed_vector, section_tag, doc_id, embed_vector, top_k))
            print("\n".join(row[0] for row in cur.fetchall()))
        # print("\n".join(row[0] for row in cur.fetchall()))
        for row in cur.fetchall():
            chunk = Chunk(
                chunk_id=row[1],
                text=row[3],
                section_tag=row[4],
                page_number=row[5],
                doc_id=row[6]
            )
            score = 1 - row[0]
            retrievedpg_chunks.append(RetrievedChunk(chunk=chunk, score=np.float32(score)))
        if len(retrievedpg_chunks) < top_k:
            warnings.warn("Not enough retrieved chunks to satisfy top_k requirement.")
    return retrievedpg_chunks


