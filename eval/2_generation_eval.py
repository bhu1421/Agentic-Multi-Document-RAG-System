"""
Layer 2 Evaluation — Generation & Grounding (LLM-as-Judge + LangSmith Feedback).

Uses ONE structured Pydantic judge call per question to score 4 separate metrics:
- Faithfulness (Groundedness): Every claim & number supported by retrieved context?
- Answer Correctness: Matches the verified reference answer in meaning & numbers?
- Answer Relevance: Directly answers the question without rambling?
- Citation Accuracy: Do inline [file.pdf, p.X] tags actually support the claims next to them?

Usage:
    python eval/2_generation_eval.py
"""

from common import (
    call_with_429_retry,
    ensure_langsmith_dataset,
    langsmith_status_line,
    load_dataset,
    log_metrics,
    mean,
    pace,
    write_report,
)
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend import config
from backend.graph import format_context_with_citations
from backend.pipeline import get_answer


class GenerationJudge(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0, description="1.0 if every claim is supported by Passages; 0.0 if fabricated.")
    answer_correctness: float = Field(ge=0.0, le=1.0, description="1.0 if matches Reference Answer facts/numbers; 0.0 if wrong.")
    answer_relevance: float = Field(ge=0.0, le=1.0, description="1.0 if directly answers Question; 0.0 if off-topic/evasive.")
    citation_accuracy: float = Field(ge=0.0, le=1.0, description="1.0 if inline [file, p.X] tags match Passages and support the claims; 0.0 if missing/wrong.")
    reasoning: str = Field(description="One concise sentence explaining the lowest score.")


_JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict RAG evaluation judge. Score each metric independently from 0.0 to 1.0:\n"
        "- faithfulness: Are ALL claims/numbers in ACTUAL_ANSWER supported by PASSAGES?\n"
        "- answer_correctness: Does ACTUAL_ANSWER match REFERENCE_ANSWER accurately?\n"
        "- answer_relevance: Does ACTUAL_ANSWER directly answer QUESTION?\n"
        "- citation_accuracy: Are inline [filename, p.X] citations present, valid in PASSAGES, and accurate?\n"
        "Return strict structured scores.",
    ),
    (
        "human",
        "QUESTION: {question}\n\n"
        "REFERENCE_ANSWER: {reference}\n\n"
        "PASSAGES:\n{passages}\n\n"
        "ACTUAL_ANSWER:\n{answer}",
    ),
])


def _judge(question: str, reference: str, passages: str, answer: str) -> GenerationJudge:
    llm = config.get_llm(model_name=config.LLM_MODEL, temperature=0.0)
    chain = _JUDGE_PROMPT | llm.with_structured_output(GenerationJudge)
    raw = call_with_429_retry(
        lambda: chain.invoke(
            {"question": question, "reference": reference, "passages": passages[:6000], "answer": answer},
            config={"run_name": "generation_judge", "tags": ["eval", "judge"]},
        )
    )
    return GenerationJudge(**raw) if isinstance(raw, dict) else raw


def main() -> None:
    items = load_dataset("generation")
    ds_id = ensure_langsmith_dataset(
        "study-eval-generation",
        items,
        description="Layer 2 generation & grounding eval with reference answers.",
    )
    print(f"Layer 2 — Generation Eval | {len(items)} queries | dataset_id={ds_id or 'local'}\n")

    rows = []
    errors = 0

    for item in items:
        res = get_answer(query=item["query"], chat_history=[], enable_reranker=True, enable_web_search=False)
        if res is None:
            errors += 1
            rows.append({**item, "error": True, "faithfulness": 0.0, "answer_correctness": 0.0, "answer_relevance": 0.0, "citation_accuracy": 0.0, "reasoning": "Pipeline error"})
            print(f"  [{item['id']:02d}/{len(items)}] ERROR  {item['query'][:45]}")
            pace(10.0)
            continue

        passages = format_context_with_citations(res["context"])
        try:
            verdict = _judge(item["query"], item["reference_answer"], passages, res["answer"])
            scores = {
                "faithfulness": verdict.faithfulness,
                "answer_correctness": verdict.answer_correctness,
                "answer_relevance": verdict.answer_relevance,
                "citation_accuracy": verdict.citation_accuracy,
            }
            log_metrics(res.get("run_id"), scores, comment=verdict.reasoning[:200])
            rows.append({**item, "error": False, **scores, "reasoning": verdict.reasoning})
            print(
                f"  [{item['id']:02d}/{len(items)}] Faith={verdict.faithfulness:.2f}  "
                f"Corr={verdict.answer_correctness:.2f}  Rel={verdict.answer_relevance:.2f}  "
                f"Cite={verdict.citation_accuracy:.2f}  {item['query'][:38]}"
            )
        except Exception as exc:
            errors += 1
            rows.append({**item, "error": True, "faithfulness": 0.0, "answer_correctness": 0.0, "answer_relevance": 0.0, "citation_accuracy": 0.0, "reasoning": f"Judge error: {exc}"})
            print(f"  [{item['id']:02d}/{len(items)}] JUDGE_ERR  {exc}")

        pace(10.0)

    valid = [r for r in rows if not r["error"]]
    agg = {k: mean([r[k] for r in valid]) for k in ("faithfulness", "answer_correctness", "answer_relevance", "citation_accuracy")}

    lines = [
        "# Layer 2 — Generation & Grounding Evaluation",
        "",
        f"> Model/Judge: `{config.LLM_MODEL}` | LangSmith: {langsmith_status_line()} | Errors: `{errors}/{len(rows)}`",
        "",
        "## Aggregate Metrics (valid scored runs only)",
        "",
        "| Metric | Score | Target |",
        "|---|---:|---:|",
        f"| **Faithfulness (Groundedness)** | **{agg['faithfulness']:.2f}** | ≥ 0.85 |",
        f"| **Answer Correctness** | **{agg['answer_correctness']:.2f}** | ≥ 0.80 |",
        f"| **Answer Relevance** | **{agg['answer_relevance']:.2f}** | ≥ 0.85 |",
        f"| **Citation Accuracy** | **{agg['citation_accuracy']:.2f}** | ≥ 0.85 |",
        f"| **Error Rate** | **{errors}/{len(rows)}** | 0 |",
        "",
        "## Per-Query Breakdown",
        "",
        "| # | Category | Faith | Correct | Relev | Cite | Note |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        note = r["reasoning"].replace("\n", " ").replace("|", "/")[:70]
        lines.append(
            f"| {r['id']} | `{r['category']}` | {r['faithfulness']:.2f} | {r['answer_correctness']:.2f} "
            f"| {r['answer_relevance']:.2f} | {r['citation_accuracy']:.2f} | {note} |"
        )

    print(
        f"\nFaith={agg['faithfulness']:.2f} | Corr={agg['answer_correctness']:.2f} | "
        f"Rel={agg['answer_relevance']:.2f} | Cite={agg['citation_accuracy']:.2f} | Errors={errors}/{len(rows)}"
    )
    write_report("2_generation.md", lines)


if __name__ == "__main__":
    main()
