from ollama import chat
from pydantic import BaseModel, Field
from typing import Literal
from config import JUDGE_MODEL, JUDGE_PROVIDER


class Verdict(BaseModel):
    reasoning: str = Field(
        description="At most three short sentences: which key facts of the expected answer the answer states, and which are missing."
    )
    verdict: Literal["correct", "partial", "wrong"] = Field(
        description="correct = every key fact stated; partial = some but not all stated; wrong = none stated or contradicted."
    )


def judge_response(question: str, expected_answer: str, response: str, evidence: str) -> Verdict:
    if JUDGE_PROVIDER != "ollama":
        raise ValueError(f"Unsupported JUDGE_PROVIDER: {JUDGE_PROVIDER}")

    prompt = f"""You are a strict grader. Grade the ANSWER against the EXPECTED ANSWER.

    How to grade:
    1. List the key facts in the EXPECTED ANSWER. A key fact is a specific value, name, term or point that the question asks for.
    2. For each key fact, check whether the ANSWER states it. Use only the text of the ANSWER. Do not credit a fact that appears only in the EXPECTED ANSWER or the EVIDENCE, and do not assume the ANSWER means something it does not say.
    A key fact counts as stated if the ANSWER says it in other words (a paraphrase). A vague hint does not count. Exact numbers, names and technical terms that the question asks for must appear.
    3. Choose the verdict.

    Verdicts:
    - "correct": every key fact is stated in the ANSWER.
    - "partial": at least one key fact is stated in the ANSWER (a paraphrase counts), but not all of them, and nothing contradicts the EXPECTED ANSWER.
    - "wrong": no key fact is stated. This includes the case where the specific value, name or term the question asks for is missing or different, even if the ANSWER says related things. It also includes an ANSWER that contradicts the EXPECTED ANSWER.

    Rules:
    - The EXPECTED ANSWER alone defines the key facts. Use the EVIDENCE only to check them. Do not add requirements that appear only in the EVIDENCE.
    - Numbers match if they are numerically equal. Ignore formatting such as trailing zeros, commas, spaces or a % sign (1646 equals 1646.00). Different numbers are wrong.
    - Parts of the EXPECTED ANSWER that are marked optional, or that only give the purpose or background, are not key facts. Do not penalise their absence.
    - Extra details in the ANSWER that do not contradict the EVIDENCE do not lower the verdict.
    - Do not reward length or confident wording.

    <question>
    {question}
    </question>
    <expected_answer>
    {expected_answer}
    </expected_answer>
    <answer>
    {response}
    </answer>
    <evidence>
    {evidence}
    </evidence>

    Respond in JSON. Write reasoning first (at most three short sentences naming the key facts that are present or missing), then the verdict."""

    result = chat(
        model=JUDGE_MODEL,
        format=Verdict.model_json_schema(),
        options={"temperature": 0.0, "num_predict": 300},
        think=False,
        messages=[{"role": "user", "content": prompt}],
    )
    return Verdict.model_validate_json(result.message.content)
