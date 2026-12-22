#langgraph libraries
from operator import add
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
import pandas as pd
import time
import warnings
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, field_validator
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import Literal
from ollama import chat
import pymupdf
import os
import re
import numpy as np
import json
from pipeline import check_citation
import psycopg
import os
import json
from dotenv import load_dotenv
import numpy as np
from pgvector.psycopg import register_vector
from langgraph.runtime import Runtime
from collections import Counter
import string
from config import POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_DB

# Load models and set up database connection
model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")
conn = psycopg.connect(dbname=POSTGRES_DB, user=POSTGRES_USER, host=POSTGRES_HOST, password=POSTGRES_PASSWORD, autocommit = True, port=POSTGRES_PORT)
register_vector(conn)
refusal_text = "Sorry context doesn't have enough details to answer the question."

#pydantic models for state and data structures
class Chunk(BaseModel):
    text: str
    chunk_id: str
    section_tag: Literal["References", "Content", "Appendix"]
    page_number: int = Field(ge=1)
    doc_id: str

class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float

class Citation(BaseModel):
    page_number: int = Field(ge=1)
    doc_id: str

class AnswerSentence(BaseModel):
    text: str
    citations: list[Citation]

class Answer(BaseModel):
    sentences: list[AnswerSentence] = Field(min_length=1)

class GradedDocument(BaseModel):
    relevance: Literal["Yes", "Partly", "No"]

class Questions(BaseModel):
    questions: str
    @field_validator("questions")
    @classmethod
    def check_questions(cls, val: str) -> str:
        val = val.strip()
        if not val:
            raise ValueError("questions must be non-empty strings")
        return val

#State model for the RAG system
class RagState(TypedDict):
    query: str
    search_query: str
    retrieved_docs: list[RetrievedChunk]
    document_relevancy: list[Literal["Yes", "Partly", "No"]] | None
    rewrite_status: Literal["Success", "Fallback"] | None
    grade: Literal["correct", "ambiguous", "incorrect"]
    grade_history: Annotated[list[dict], add]
    outcome: Literal["Answered", "Refused"]
    refused_by: Literal["router", "grader", "retry_limit", "hallucination_grader", "answer_grader", "generator", "rewrite_question"] | None
    answer: Answer | None
    citation_check: list[tuple[bool, Citation]] | Literal["Refusal"] | None
    hallucination_ok: bool | None
    answer_ok: bool | None
    context: list[RetrievedChunk]
    path: Annotated[list[str], add]
    latency: float
    retries: int

#Runtime configuration for the RAG system
class RuntimeContext(TypedDict):
    top_k: int
    section_tag: str
    use_index: bool
    max_retries: int
    debug: bool
    doc_id: str | None
    ef_search: int | None

def extract_tokens(question):
    tokens = []
    for idx, q in enumerate(question.split()):
        token = q.strip(string.punctuation)
        if (
            any(char.isdigit() for char in token)
            or "-" in token
            or (token.isupper() and len(token) >= 2)
            or (token[:1].isupper() and idx != 0)
        ):
            tokens.append(token.lower())
    return tokens

def mask_pii(text):
    # Mask email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', '[EMAIL]', text)
    # Mask phone numbers (simple pattern, can be improved)
    text = re.sub(r'\b\d{3}[-.\s]??\d{3}[-.\s]??\d{4}\b', '[PHONE]', text)
    return text

def mask_answer(answer: Answer):
    for sentence in answer.sentences:
        sentence.text = mask_pii(sentence.text)
    return answer

# retrieval node
def retrievepg(state: RagState, runtime: Runtime[RuntimeContext]):
    """
    Retrieves chunks from the PostgreSQL database based on the query embedding and section tag.

        Args:
            state (RagState): The current state containing the query and other relevant information.
            runtime (Runtime[RuntimeContext]): The runtime context containing top_k, section_tag, use_index, debug, doc_id, and ef_search.
        Returns:
            dict: A dictionary containing the retrieved documents and the path to the retrieval step.
            """
    retrievedpg_chunks = []
    query = state["search_query"]
    top_k = runtime.context["top_k"]
    section_tag = runtime.context["section_tag"]
    use_index = runtime.context["use_index"]
    debug = runtime.context["debug"]
    doc_id = runtime.context["doc_id"]
    ef_search = runtime.context["ef_search"]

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
        if state["retries"] > 0:
            new_retrieved = []
            for new_chunk in retrievedpg_chunks:
                if new_chunk.chunk.chunk_id not in [chunk.chunk.chunk_id for chunk in state["retrieved_docs"]]:
                    new_retrieved.append(new_chunk)
            retrievedpg_chunks = state["retrieved_docs"] + new_retrieved
    return {"retrieved_docs": retrievedpg_chunks, "path": ["retrieve"]}

def grader(state: RagState, runtime: Runtime[RuntimeContext]):
    start_time = time.perf_counter()
    prompt = "You are an AI assistant that helps in grade the retrieved documents based on their relevance to the query." 
    rules = "\n - Yes: if it contains information that helps answer the question." \
            "\n - Partly: if it contains some information that helps answer the question but not all." \
            "\n - No: the chunk does not contain information that helps answer the question, including a chunk that only mentions the same topic or shares keywords."
    prompt += "\n\nRules:\n" + rules
    retrieved_docs = state["retrieved_docs"]
    query = state["query"]
    graded_docs = []
    for doc in retrieved_docs:
        text = doc.chunk.text
        chunk_prompt = f"\n\nDocument:\n{text}\n"
        query_prompt = f"\n\nQuery:\n{query}\n"
        final_prompt = prompt + query_prompt + chunk_prompt 
        response = chat(
                model='llama3.2:3b',
                format=GradedDocument.model_json_schema(),
                options={'temperature': 0.0},
                messages=[{'role': 'user', 'content': final_prompt}],
            )
        answer_text = GradedDocument.model_validate_json(response.message.content)
        graded_docs.append(answer_text.relevance)
    Yes_count = graded_docs.count("Yes")
    Partly_count = graded_docs.count("Partly")
    latency = time.perf_counter() - start_time
    if Yes_count >= 1:
        return {"document_relevancy": graded_docs, "grade": "correct", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]],"grade": "correct"}], "path": ["grader"], "latency": latency}
    elif Partly_count >= 1:
        return {"document_relevancy": graded_docs, "grade": "ambiguous", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]], "grade": "ambiguous"}], "path": ["grader"], "latency": latency}
    else:
        return {"document_relevancy": graded_docs, "grade": "incorrect", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]], "grade": "incorrect"}], "path": ["grader"], "latency": latency}

def joint_grader(state: RagState, runtime: Runtime[RuntimeContext]):
    start_time = time.perf_counter()
    prompt = "You are an AI assistant that helps in grade the retrieved documents based on their relevance to the query." 
    rules = "\n - Yes: if the documents contain information that helps answer the question." \
            "\n - Partly: if the documents contain some information that helps answer the question but not all." \
            "\n - No: the if the documents does not contain information that helps answer the question, including a chunk that only mentions the same topic or shares keywords."
    prompt += "\n\nRules:\n" + rules
    retrieved_docs = state["retrieved_docs"]
    query = state["query"]
    graded_docs = []
    chunk_prompt = "\n\nDocuments:\n"
    for doc in retrieved_docs:
        text = doc.chunk.text
        chunk_prompt += f"- {text}\n"
    query_prompt = f"\n\nQuery:\n{query}\n"
    final_prompt = prompt + query_prompt + chunk_prompt 
    response = chat(
            model='llama3.2:3b',
            format=GradedDocument.model_json_schema(),
            options={'temperature': 0.0},
            messages=[{'role': 'user', 'content': final_prompt}],
        )
    answer_text = GradedDocument.model_validate_json(response.message.content)
    graded_docs.append(answer_text.relevance)
    Yes_count = graded_docs.count("Yes")
    Partly_count = graded_docs.count("Partly")
    latency = time.perf_counter() - start_time
    if Yes_count >= 1:
        return {"document_relevancy": graded_docs, "grade": "correct", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]],"grade": "correct"}], "path": ["grader"], "latency": latency}
    elif Partly_count >= 1:
        return {"document_relevancy": graded_docs, "grade": "ambiguous", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]], "grade": "ambiguous"}], "path": ["grader"], "latency": latency}
    else:
        return {"document_relevancy": graded_docs, "grade": "incorrect", "grade_history": [{"query_used": state["search_query"], "labels": graded_docs, "chunk_ids": [d.chunk.chunk_id for d in state["retrieved_docs"]], "grade": "incorrect"}], "path": ["grader"], "latency": latency}


def generator(state: RagState):
    """Generates an answer sentence based on the search query and retrieved chunks.

        Args:
            query (str): The search query string.
            retrieved_chunks (list[RetrievedChunk]): The list of retrieved chunks relevant to the search query.

        Ollama model 'llama3.2:3b' is used to generate the answer based on the retrieved chunks and the query.
        The answer is generated based on the content of the retrieved chunks and the query.
        Citations are included to reference the source chunks used in generating the answer.
        If the retrieved chunks do not contain sufficient information to answer the query, respond  saying Sorry context doesn't have enough details to answer the question.
        Validate the model output to ensure it returns the expected outcome as per the Answer model.
        Returns:
            Answer: A list of generated answer sentences and corresponding citations.

    """
    query = state["query"]
    citations = []
    retrieved_chunks = state["retrieved_docs"]
    refusal_message = "Sorry context doesn't have enough details to answer the question."
    prompt = f"You are an AI assistant. Answer the following user query based on the provided context."
    rule = "\nRules:\n - Only use the information provided in the context to answer the query.\n - Include citations to the relevant chunks.\n - If the information is insufficient, respond with the refusal message. \n - Copy doc_id and page exactly as in the chunk headers. \n - Always return at least one sentence; a refusal is one sentence with an empty citations list. \n - Respond in JSON with a sentences list, where each item has text and a citations list of doc_id and page_number. \n - Answer only if the chunk/context directly answers the user query, never try to link an irrelevant content with user query."
    prompt += rule
    context_prompt = "\nContext:"
    prompt += context_prompt
    for chunk in retrieved_chunks:
        prompt += f"\nChunk Text: ({chunk.chunk.doc_id},{chunk.chunk.page_number}) {chunk.chunk.text}"
    refusal_prompt = f"\nIf the retrieved chunks do not contain sufficient information to answer the query, respond with '{refusal_message}'"
    prompt += refusal_prompt
    output_prompt = "\nPlease provide the answer with citations to the relevant chunks, citations should include doc_id and page_number."
    prompt += output_prompt
    prompt += f"\nQuery: {query}"
    start_time = time.perf_counter()
    response = chat(
        model='llama3.2:3b',
        format=Answer.model_json_schema(),
        options={'temperature': 0.0},
        messages=[{'role': 'user', 'content': prompt}],
    )
    end_time = time.perf_counter()
    latency = end_time - start_time
    answer_text = response.message.content
    try:
        answer = Answer.model_validate_json(answer_text)
    except Exception as e:
        print(f"Error validating answer: {e} Answer text: {answer_text}")
        return {"answer": None, "outcome": "Refused", "refused_by": "generator", "citation_check": "Refusal", "path": ["generator"], "latency": latency}
    answer = mask_answer(answer)
    for sentence in answer.sentences:
        citations.extend(sentence.citations)
        if refusal_message in sentence.text:
            return {"answer": answer, "outcome": "Refused", "refused_by": "generator", "citation_check": "Refusal", "path": ["generator"], "latency": latency}
    if not citations:
        return {"answer": answer, "outcome": "Refused", "refused_by": "generator", "citation_check": "Refusal", "path": ["generator"], "latency": latency}
    else:
        citation_check = check_citation(answer, state["retrieved_docs"])
        return {"answer": answer, "outcome": "Answered", "refused_by": None, "citation_check": citation_check, "path": ["generator"], "latency": latency}

def rewrite_question(state: RagState):
    question = state["query"]
    retries = state["retries"] + 1
    prompt = f"You are an AI assistant that creates alternative search query for retrieval of a collection of research papers on language models and retrieval-augmented generation. Rephrase the user’s question while preserving its meaning, so the document search can find relevant information."
    rule = "\nRules:\n - Rewrite the query to different wording or angles that are relevant to the actual query context.\n - Do not add new information or change the meaning of the query.\n - Do not add qualifiers such as a setting, era or field to the question.\n - Make sure the rare words are preserved and not replaced with common synonyms.\n - Ensure the rewritten query is grammatically correct and easy to understand as per the actual query context.\n - Return the rewritten query in JSON format."
    example = "\nExample:\n - Question: Why do transformers need positional encodings?\n - {\"questions\": \"What role do positional encodings play in the transformer architecture?\"}"
    prompt += example
    prompt += rule
    prompt += f"\nQuery: {question}"
    response = chat(
        model='llama3.2:3b',
        format=Questions.model_json_schema(),
        options={'temperature': 0.0},
        messages=[{'role': 'user', 'content': prompt}],
    )
    rewritten_text = response.message.content
    try:
        rewritten_questions = Questions.model_validate_json(rewritten_text)
    except Exception as e:
        print(f"Failed to parse rewritten questions: {e}")
        return {"search_query": question, "rewrite_status": "Fallback", "retries": retries, "path": ["rewrite_question"]}
    rw = rewritten_questions.questions
    if any(ch in rw for ch in '[]"'):
        return {"search_query": question, "rewrite_status": "Fallback", "retries": retries, "path": ["rewrite_question"]}
    actual_tokens = extract_tokens(question)
    rewritten_token = [r.strip(string.punctuation).lower() for r in rw.split()]
    if all(token in rewritten_token for token in actual_tokens):
        return {"search_query": rw, "rewrite_status": "Success", "retries": retries, "path": ["rewrite_question"]}
    else:
        return {"search_query": question, "rewrite_status": "Fallback", "retries": retries, "path": ["rewrite_question"]}

def refusal_node(state: RagState):
    if state["grade"] == "incorrect":
        return {"answer": None, "outcome": "Refused", "refused_by": "grader", "citation_check": "Refusal", "path": ["refusal_node"], "latency": 0}
    else:
        return {"answer": None, "outcome": "Refused", "refused_by": "retry_limit", "citation_check": "Refusal", "path": ["refusal_node"], "latency": 0}

def grade_router(state: RagState, runtime: Runtime[RuntimeContext]):
    max_retries = runtime.context["max_retries"]
    if state["grade"] == "correct":
        return "generator"
    if state["grade"] == "ambiguous" and state["retries"] < max_retries:
        return "rewrite_question"
    if state["grade"] == "ambiguous" and state["retries"] >= max_retries:
        return "generator"
    else:
        return "refusal"

def retrieve_router(state: RagState):
    if state["rewrite_status"] == "Success" and state["search_query"] != state["query"]:
        return "retrieve"
    else:
        return "generator"

def build_graph():
    builder = StateGraph(RagState)
    builder.add_node("grader", grader)
    builder.add_node("joint_grader", joint_grader)
    builder.add_node("retrieve", retrievepg)
    builder.add_node("generator", generator)
    builder.add_node("refusal_node", refusal_node)
    builder.add_node("rewrite_question", rewrite_question)
    builder.add_edge(START, "retrieve")
    # builder.add_edge("retrieve", "grader")
    builder.add_edge("retrieve", "joint_grader")
    builder.add_conditional_edges("joint_grader", grade_router, {"generator": "generator", "refusal": "refusal_node", "rewrite_question": "rewrite_question"})
    builder.add_conditional_edges("rewrite_question", retrieve_router, {"retrieve": "retrieve", "generator": "generator"})
    builder.add_edge("generator", END)
    builder.add_edge("refusal_node", END)

    return builder

