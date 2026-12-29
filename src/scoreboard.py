import pandas as pd
import warnings
import sys
import argparse
from pathlib import Path


def answerable_rows(df):
    """Rows whose question has an answer in the corpus (drops not-in-corpus).
    Used by retrieval and refusal metrics, which must still see refused rows."""
    return df.loc[df["expected_type"] != "not-in-corpus"].reset_index(drop=True)


def answered_rows(df):
    """Answerable rows that the system actually answered (not refused).
    Used by the citation metrics and the judge.
    Uses the 'outcome' column when present. Older files have none, so there
    a row counts as answered when it has citations (refusals have none)."""
    rows = answerable_rows(df)
    if "outcome" in rows.columns:
        mask = rows["outcome"] == "Answered"
    else:
        warnings.warn("no 'outcome' column: treating rows with citations as answered")
        mask = rows["citations"].notna()
    return rows.loc[mask].reset_index(drop=True)

def pairing_logic(doc_id, pno):
    doc_ids = str(doc_id).split()
    pages = [page.strip() for page in str(pno).split(",") if page.strip()]

    if len(doc_ids) == 1:
        pairs = [(doc_ids[0], page) for page in pages]
    elif len(doc_ids) == len(pages):
        pairs = list(zip(doc_ids, pages))
    else:
        raise ValueError(
            f"Cannot pair {len(doc_ids)} document IDs with {len(pages)} page numbers"
        )
    return pairs

def hit_top5(df):
    for idx,r in enumerate(df.itertuples(), start=0):
        did = r.expected_doc_id
        pno = r.expected_page_number
        retrieved = r.retrieved_docs
        retrieved_check = [
            ":".join(item.split(":")[:2])
            for item in str(retrieved).split("|")
            if item
        ]
        pairs = pairing_logic(doc_id=did,pno=pno)
        citations = [f"{doc_id}:{page}" for doc_id, page in pairs]
        citations = [item.strip() for item in citations]
        retrieved_check = [item.strip() for item in retrieved_check]

        matches = set(citations) & set(retrieved_check)

        df.loc[idx, "hit@top5"] = int(bool(matches))
    total_length = df.shape[0]
    hit_count = df["hit@top5"].sum()
    rate = hit_count/total_length if total_length>0 else None
    return rate, total_length,hit_count

def citation_correctness(df):
    for idx, row in df.iterrows():
        pairs = pairing_logic(
            doc_id=row["expected_doc_id"],
            pno=row["expected_page_number"],
        )
        expected = {
            f"{doc_id}:{page}".strip()
            for doc_id, page in pairs
        }

        value = row["citations"]
        answer_citations = value.split("|") if isinstance(value, str) else []
        answer_citations = [citation.strip() for citation in answer_citations]

        df.at[idx, "citation_correctness"] = int(
            bool(expected.intersection(answer_citations))
        )

    total_length = len(df)
    hit_count = int(df["citation_correctness"].sum())
    rate = hit_count / total_length if total_length else None

    return rate, total_length, hit_count

def citation_validity(df):
    """Share of valid citations in answered rows.
    Identical citations inside one answer count once; the unique citations
    are then pooled across answers. Returns (rate, unique_total, unique_valid).
    Expects answered rows only: use answered_rows(df)."""
    total = valid = 0
    for entry in df["citation_check"]:
        checks = {}
        for part in str(entry).split("|"):
            if ":" not in part:          # skips empty parts and 'Refusal'
                continue
            verdict, _, citation = part.partition(":")
            checks[citation.strip()] = verdict.strip() == "True"
        total += len(checks)
        valid += sum(checks.values())
    rate = valid / total if total else None
    return rate, total, valid

def correct_refusals(df):
    df_not_in_corpus = df[df["expected_type"] == 'not-in-corpus']
    df_refused = df_not_in_corpus[df_not_in_corpus['outcome'] == "Refused"]
    total_rows = df_not_in_corpus.shape[0]
    total_refused = df_refused.shape[0]
    rate = total_refused/total_rows if total_rows>0 else None

    return rate, total_rows, total_refused

def false_refusals(df):
    df_answerable = df[df["expected_type"] != 'not-in-corpus']
    df_refused = df_answerable[df_answerable['outcome'] == "Refused"]
    total_rows = df_answerable.shape[0]
    total_refused = df_refused.shape[0]
    rate = total_refused/total_rows if total_rows>0 else None

    return rate, total_rows, total_refused

def latency(df):
    df_otucome_median = df.groupby("outcome")["total_time"].median()
    answered_median = df_otucome_median.get("Answered", None)
    refused_median = df_otucome_median.get("Refused", None)
    time_percentiles = df["total_time"].quantile([0.90,0.95])
    p90 = time_percentiles.values[0]
    p95 = time_percentiles.values[1]
    n = df["total_time"].notna().sum()
    max_time = df["total_time"].max()
    overall_median = df["total_time"].median()

    return n, p90, p95, max_time, overall_median, answered_median, refused_median


# ---------------------------------------------------------------- runner ----
ROOT = Path(__file__).resolve().parent.parent
RESULT_PATH = ROOT / "output" / "retrieval_eval.xlsx"
DATASET = ROOT / "data" / "input" / "evaluation_dataset.xlsx"


def load_results(results_path):
    """Read a results file and take expected_answer / evidence from the dataset
    (the dataset is the single source of truth; copies in old result files can be stale).
    Not-in-corpus rows have no expected document or page, so those stay empty.."""
    ds = pd.read_excel(DATASET)
    df = pd.read_excel(results_path)
    ds = ds.rename(columns={"doc_id": "expected_doc_id", "page_number": "expected_page_number"})
    dataset_cols = ["expected_doc_id", "expected_page_number", "expected_answer", "evidence"]
    df = df.drop(columns=dataset_cols, errors="ignore").merge(
        ds[["question"] + dataset_cols], on="question", how="left"
    ).reset_index(drop=True)
    unmatched = int(answerable_rows(df)["expected_answer"].isna().sum())
    if unmatched:
        warnings.warn(f"{unmatched} answerable rows did not match the dataset on question text")
    return df


def rate_row(name, result):
    """(rate, total, count) -> one table row: (name, value, n, note)."""
    rate, total, count = result
    value = "n/a" if rate is None else f"{rate:.1%}"
    return [(name, value, total, f"{int(count)} of {total}")]


def seconds(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:.1f}s"


def latency_rows(df):
    n, p90, p95, max_time, median, answered_median, refused_median = latency(df)
    return [
        ("latency median", seconds(median), n,
         f"answered {seconds(answered_median)}, refused {seconds(refused_median)}"),
        ("latency p90 / p95", f"{seconds(p90)} / {seconds(p95)}", n, "p95 is close to the max on small runs"),
        ("latency max", seconds(max_time), n, ""),
    ]


# Each entry: (name, function(df) -> list of table rows). Functions are values,
# so the runner is one loop; a metric that fails is reported and the rest still run.
METRICS = [
    ("hit@5", lambda df: rate_row("hit@5", hit_top5(answerable_rows(df)))),
    ("citation correctness", lambda df: rate_row("citation correctness", citation_correctness(answered_rows(df)))),
    ("citation validity", lambda df: rate_row("citation validity", citation_validity(answered_rows(df)))),
    ("correct refusals", lambda df: rate_row("correct refusals", correct_refusals(df))),
    ("false refusals", lambda df: rate_row("false refusals", false_refusals(df))),
    ("latency", latency_rows),
]


def judge_rows(df):
    """LLM judge on answered rows. Slow (about 13 s per row) and needs Ollama running."""
    from judge import judge_response            # lazy import: only needed with --judge

    rows = answered_rows(df)
    verdicts = [
        judge_response(r.question, r.expected_answer, r.response, r.evidence).verdict
        for r in rows.itertuples()
    ]
    n = len(verdicts)
    counts = {v: verdicts.count(v) for v in ("correct", "partial", "wrong")}
    out = [
        ("judge correct", f"{counts['correct'] / n:.1%}" if n else "n/a", n,
         f"correct {counts['correct']} / partial {counts['partial']} / wrong {counts['wrong']}"),
        ("judge correct+partial", f"{(counts['correct'] + counts['partial']) / n:.1%}" if n else "n/a", n, ""),
    ]
    if "accuracy" in rows.columns:
        manual = rows["accuracy"].astype(str).str.strip().str.lower()
        labelled = manual.isin(["correct", "partial", "wrong"])
        if labelled.any():
            agree = sum(v == m for v, m, ok in zip(verdicts, manual, labelled) if ok)
            out.append(("judge vs manual labels", f"{agree / labelled.sum():.1%}", int(labelled.sum()),
                        f"{agree} agree; judge is stricter than the manual labels"))
    return out


def run_scorecard(df, with_judge=False, only_hit=False):
    table = []
    jobs = list(METRICS)
    if with_judge:
        jobs.append(("judge", judge_rows))
    for name, fn in jobs:
        try:
            if only_hit and name == "hit@5":
                table.extend(fn(df))
            elif not only_hit:
                table.extend(fn(df))
            else:
                continue
        except KeyError as exc:
            table.append((name, "skipped", "", f"missing column {exc}"))
        except Exception as exc:
            table.append((name, "ERROR", "", f"{type(exc).__name__}: {exc}"))
    table.append(("faithfulness", "not built", "", "needs the retrieved chunk text"))
    return table


def print_table(title, counts, table):
    print(f"\nScorecard: {title}")
    print(counts)
    print("-" * 96)
    print(f"{'metric':<26}{'value':<16}{'n':<6}note")
    print("-" * 96)
    for name, value, n, note in table:
        print(f"{name:<26}{value:<16}{str(n):<6}{note}")
    print("-" * 96)


def main():
    parser = argparse.ArgumentParser(description="Print the evaluation scorecard for one results file.")
    parser.add_argument("results_file", help="path to a results .xlsx file, e.g. results/crag_joint_grader_test4.xlsx")
    parser.add_argument("--fail_under", type = float, default=0.89)
    parser.add_argument("--only_hit", action = "store_true", help="restrict to hit@top5")
    parser.add_argument("--load_only", action = "store_true", help="only to load index")
    parser.add_argument("--skip_load", action = "store_true", help="skip indexing")
    parser.add_argument("--judge", action="store_true",
                        help="also run the LLM judge (needs Ollama; about 13 s per answered row)")
    args = parser.parse_args()

    df = load_results(args.results_file)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # counts line only; the metrics warn for themselves
        counts = (f"rows: {len(df)} total, {len(answerable_rows(df))} answerable, "
                  f"{len(answered_rows(df))} answered")
    print_table(Path(args.results_file).name, counts, run_scorecard(df, with_judge=args.judge, only_hit=args.only_hit))
    rate, _, __ = hit_top5(answerable_rows(df))
    if rate < args.fail_under:
        print("!!!!!!!FAILED: hit@5 0.889 is under the threshold 0.9!!!!!")
        sys.exit(1)

if __name__ == "__main__":
    main()
