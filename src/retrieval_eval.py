from utils import load_index, retrievepg
import pandas as pd
from pathlib import Path
import json
import argparse
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
QUESTION_PATH = ROOT / "data" / "input" / "evaluation_dataset.xlsx"
RESULT_PATH = ROOT / "output" / "retrieval_eval.xlsx"
FIXTURE_PATH = ROOT / "results" / "fixture.json"

def main(load_only=False,skip_load=False):
    questions_df = pd.read_excel(QUESTION_PATH)
    top_k = 1
    section_tag = "Content"
    ef_search = 400
    paper = None
    use_index = True
    debug = False
    #load index
    if not skip_load:
        with open(FIXTURE_PATH, encoding="utf-8") as f:
            fixture_data = json.load(f)
        for doc_id, items in fixture_data.items():
            documents = [Document(page_content=i["text"], metadata=i["metadata"]) for i in items]
            load_index(documents, doc_id)
    if load_only:
        return
    #retrieve and save results
    results = []
    for idx, row in questions_df.iterrows():
        citations = []
        question = row["question"]
        expected_answer = row["expected_answer"]
        expected_doc_id = row["doc_id"]
        expected_page_number = row["page_number"]
        expected_type = row["type"]
        evidence = row["evidence"]
        retrieved_docs = retrievepg(question, top_k=top_k, section_tag=section_tag, use_index=use_index, debug=debug, doc_id=paper, ef_search=ef_search)
        if retrieved_docs:
            top_chunk = max(retrieved_docs, key=lambda item: item.score)
        results.append({
            "question": question,
            "retrieved_docs": "|".join([retrieved_doc.chunk.doc_id+":"+str(retrieved_doc.chunk.page_number)+":score"+str(retrieved_doc.score) for retrieved_doc in retrieved_docs]),
            "top_chunk": top_chunk.chunk.doc_id+":"+str(top_chunk.chunk.page_number)+":"+top_chunk.chunk.text[:150] +":score"+str(top_chunk.score) if retrieved_docs else None,
            "response": None,
            "hit_top5":"",
            "accuracy":"",
            "notes":"",
            "citations": "|".join([c.doc_id+":"+str(c.page_number) for c in citations]) if citations else None,
            "citation_check": None,
            "expected_answer": expected_answer,
            "expected_doc_id": expected_doc_id,
            "expected_page_number": expected_page_number,
            "expected_type": expected_type,
            "evidence": evidence
        })
    results_df = pd.DataFrame(results)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_excel(RESULT_PATH, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the retrieval-eval flow.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--load_only", action="store_true", help="only to load index")
    group.add_argument("--skip_load", action="store_true", help="skip indexing")
    args = parser.parse_args()
    load_only = args.load_only
    skip_load = args.skip_load
    main(load_only=load_only,skip_load=skip_load)
