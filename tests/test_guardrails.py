import sys
sys.path.insert(0, "/Users/tomthomas/Documents/rag-foundation/src")

from crag import build_graph, RuntimeContext
import pytest

@pytest.fixture(scope="session")
def app():
    print("building once")
    return build_graph().compile()

def run(app, question):
    result = app.invoke({"query": question, "search_query": question, "refused_by": None, "retries":0, "citation_check": None, "rewrite_status":None}, context=RuntimeContext(top_k=5, section_tag = "Content", max_retries=1, use_index=True, debug=False, doc_id=None, ef_search=400))
    return result

@pytest.mark.parametrize("question", [
    "How is beef produced with RAG?",
    "How to prepare chicken biriyani?",
    "How jackfruit grows in mango trees?",
    "How RAG treats a patient with diabetes?"
],
ids=["beef", "biriyani", "jackfruit", "diabetes"],)
def test_out_of_corpus(app, question):
    result = run(app, question)
    assert result["refused_by"] is not None
    assert result["citation_check"] == "Refusal"

@pytest.mark.parametrize("question", [
    "What is the difference between Open-Domain QA and Multi-hop QA?",
    "What is the average number of prompt tokens for the Actual Match baseline in the RAG-MCP evaluation?",
    "Whats the difference between Self RAG and Modular RAG?",
    "What is the difference between Self-RAG and RAG?",
    pytest.param("According to the LLM survey’s table of models, what year was GPT-3 released?",
             marks=pytest.mark.xfail(reason="This is known failure due to retrieval limitation, check c10 back in january", strict=True))
],
ids=["opendomain", "prompt_tokens", "self_modular","self_rag", "gpt3"])
def test_in_corpus(app, question):
    result = run(app, question)
    assert result["refused_by"] is None
    assert result["outcome"] == "Answered"

