from pydantic import BaseModel, Field
from typing import Literal
from crag import AnswerSentence

class AskRequest(BaseModel):
    question: str = Field(min_length=1,
                          max_length=1000,
                          description="The question to ask")
    doc_id: str | None = None

class AskResponse(BaseModel):
    answer: list[AnswerSentence] | None = None
    refused: bool
    refused_by: Literal["router", "grader", "retry_limit", "hallucination_grader", "answer_grader", "generator", "rewrite_question"] | None = None
    path: list[str]
    latency: float 

class IngestResponse(BaseModel):
    filename: str
    doc_id: str
    page_count: int
    chunk_count: int
    size_bytes: int