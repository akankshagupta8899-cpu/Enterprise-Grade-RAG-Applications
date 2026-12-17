"""
Phase 2 — RAGAS + Tool Correctness metrics.
Uses JUDGE_GROQ key so production GROQ_API_KEY is never exhausted by eval runs.
All LLM-based metrics run in batches of 5 with 30s cooldowns between sub-batches
and 60s cooldowns between experiments — calibrated for Groq's 6,000 TPM on_demand tier.
Contexts are truncated to 300 chars (2 chunks max) so no single request exceeds the limit.
"""

import httpx
import os
import asyncio
import logfire
import pandas as pd
from openai import AsyncOpenAI


from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas import SingleTurnSample
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = "openai/gpt-oss-120b"
COOLDOWN_STANDARD = 62
COOLDOWN_MINI = 40       # between individual samples — lets sliding TPM window recover (~2,800 tok/sample)
GENERAL_BATCH_SIZE = 1  # one sample at a time: abatch_score fires calls concurrently per sample,
                         # so batch>1 stacks multiple samples' async calls inside the same second
CONTEXT_TRUNCATE = 2000  # chars per context chunk — reduces single request from ~7,700 to ~400 tokens
CONTEXT_LIMIT = 5       # number of context chunks passed to RAGAS per sample


def _build_judge():
    api_key = os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=httpx.Timeout(120.0,connect=30.0),max_retries=3)
    llm = llm_factory(JUDGE_MODEL, provider="openai", client=client, max_tokens=4096)
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        use_api=False,
    )
    return llm, embeddings

async def _cooldown(seconds: int, label: str, status_cb=None):
    msg = f"⏳ {seconds}s cooldown after {label} (Groq TPM buffer)..."
    if status_cb:
        status_cb(msg)
    for _ in range(seconds // 10):
        await asyncio.sleep(10)
    if status_cb:
        status_cb(f"✅ Ready — starting next experiment.")



def _prep_samples(golden_dataset: dict) -> list:
    """
    Returns samples with actual responses and actual retrieved contexts.
    Never substitutes golden relevant_contexts for missing retrieved contexts.
    """
    valid = []
    skipped_no_context = 0

    for s in golden_dataset["rag_samples"]:
        response = s.get("actual_response", "").strip()

        if not response:
            continue

        # Use ONLY contexts actually retrieved by the live RAG pipeline.
        raw_contexts = s.get("actual_contexts") or []

        if not raw_contexts:
            skipped_no_context += 1
            continue

        contexts = [
            str(c)[:CONTEXT_TRUNCATE]
            for c in raw_contexts[:CONTEXT_LIMIT]
            if c
        ]

        if not contexts:
            skipped_no_context += 1
            continue

        valid.append({
            **s,
            "actual_contexts": contexts
        })

    print(
        f"RAGAS PREPARATION: "
        f"{len(valid)} valid samples, "
        f"{skipped_no_context} skipped due to missing retrieved contexts."
    )

    return valid


def _score_df(metric_key: str, samples: list, scores) -> pd.DataFrame:

    if len(samples) != len(scores):
        raise ValueError(
            f"{metric_key}: Sample/score count mismatch. "
            f"Samples={len(samples)}, Scores={len(scores)}"
        )

    rows = []

    for idx, (sample, result) in enumerate(zip(samples, scores)):
        score = result.value

        if score is None:
            raise ValueError(
                f"{metric_key}: Missing score at index {idx}. "
                f"Question={sample['question'][:100]}"
            )

        rows.append({
            "question": sample["question"][:65],
            metric_key: round(float(score), 3)
        })

    return pd.DataFrame(rows)



async def _batched_score(metric, inputs: list, samples: list, status_cb=None, label: str = "") -> list:
    """
    Runs abatch_score in chunks of GENERAL_BATCH_SIZE with cooldowns between chunks.
    Keeps each burst under 6,000 TPM on Groq's on_demand tier.
    """
    all_scores = []
    batches = [inputs[i : i + GENERAL_BATCH_SIZE] for i in range(0, len(inputs), GENERAL_BATCH_SIZE)]
    for b_idx, batch in enumerate(batches):
        if b_idx > 0:
            await _cooldown(COOLDOWN_MINI, f"{label} batch {b_idx}", status_cb)
        scores = await metric.abatch_score(batch)
        all_scores.extend(scores)
    return all_scores


async def _run_metric_safely(
    metric_key: str,
    metric_name: str,
    operation,
    results: dict,
    failures: list,
    status_cb=None,
    on_update=None,
):
    """Run one metric independently and preserve successful results."""

    try:
        # Execute the metric operation only once
        df = await operation
        results[metric_key] = df


        if on_update:
            on_update({**results, "failures": failures})

        logfire.info(
            f"{metric_name} completed successfully",
            average_score=round(df[metric_key].mean(), 3),
        )

        return True

    except Exception as exc:
        error_message = repr(exc)

        failures.append({
            "metric_key": metric_key,
            "metric": metric_name,
            "error": error_message,
        })

        if on_update:
            on_update({**results, "failures": failures})

        logfire.error(
            f"{metric_name} evaluation failed",
            error=error_message,
        )

        if status_cb:
            status_cb(
                f"❌ {metric_name} failed: {error_message}"
            )

        return False


async def run_all_metrics(
    golden_dataset: dict,
    status_cb=None,
    selected_metrics=None,
    existing_results=None,
    on_update=None,
) -> dict:
    """
    Runs selected RAGAS and Tool Correctness metrics.
    Preserves previously successful results and retries selected failures independently.
    """

    samples = _prep_samples(golden_dataset)

    if not samples:
        raise ValueError(
            "No samples with actual_response and actual_contexts found. "
            "Run Phase 1 first."
        )

    # None means execute all metrics
    all_metrics = {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
        "tool_correctness",
    }

    if selected_metrics is None:
        selected_metrics = all_metrics.copy()
    else:
        selected_metrics = set(selected_metrics)

    unknown_metrics = selected_metrics - all_metrics
    if unknown_metrics:
        raise ValueError(f"Unknown metrics: {unknown_metrics}")

    # Preserve previously successful results
    results = dict(existing_results or {})
    previous_failures = results.pop("failures", [])

    # Keep failures only for metrics not being retried
    failures = [
        failure
        for failure in previous_failures
        if failure.get("metric_key") not in selected_metrics
    ]

    # Initialize judge only when LLM-based metrics are selected
    llm_metrics = all_metrics - {"tool_correctness"}

    if selected_metrics & llm_metrics:
        judge_llm, ragas_embeddings = _build_judge()
    else:
        judge_llm = None
        ragas_embeddings = None

    # ── Metric 1: Faithfulness ──────────────────────────────────
    async def run_faithfulness():
        faithfulness_samples = [
            s for s in samples
            if (
                s.get("question", "").strip()
                and s.get("actual_response", "").strip()
                and s.get("actual_contexts")
                and all(
                    isinstance(c, str) and c.strip()
                    for c in s["actual_contexts"]
                )
            )
        ]

        if not faithfulness_samples:
            raise ValueError("No valid Faithfulness samples found.")
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in faithfulness_samples
        ]

        scores = await _batched_score(
            Faithfulness(llm=judge_llm),
            inputs,
            faithfulness_samples,
            status_cb,
            "Faithfulness",
        )

        return _score_df("faithfulness", faithfulness_samples, scores)

    # ── Metric 2: Answer Relevancy ──────────────────────────────
    async def run_answer_relevancy():
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            AnswerRelevancy(
                llm=judge_llm,
                embeddings=ragas_embeddings,
            ),
            inputs,
            samples,
            status_cb,
            "Answer Relevancy",
        )

        return _score_df("answer_relevancy", samples, scores)

    # ── Metric 3: Context Precision ─────────────────────────────
    async def run_context_precision():
        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            ContextPrecision(llm=judge_llm),
            inputs,
            samples,
            status_cb,
            "Context Precision",
        )

        return _score_df("context_precision", samples, scores)

    # ── Metric 4: Context Recall ────────────────────────────────
    async def run_context_recall():
        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            ContextRecall(llm=judge_llm),
            inputs,
            samples,
            status_cb,
            "Context Recall",
        )

        return _score_df("context_recall", samples, scores)

    # ── Metric 5: Answer Correctness ────────────────────────────
    async def run_answer_correctness():
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "reference": s["reference"],
            }
            for s in samples
        ]

        scores = await _batched_score(
            AnswerCorrectness(
                llm=judge_llm,
                embeddings=ragas_embeddings,
            ),
            inputs,
            samples,
            status_cb,
            "Answer Correctness",
        )

        return _score_df("answer_correctness", samples, scores)

    # ── Metric 6: Tool Correctness (no LLM) ─────────────────────
    async def run_tool_correctness():
        tool_rows = []

        for s in samples:
            called = set(s.get("actual_tools_called") or [])
            expected = set(s.get("expected_tools") or [])

            union = len(called | expected)
            score = (
                len(called & expected) / union
                if union > 0
                else 0.0
            )

            tool_rows.append({
                "question": s["question"][:65],
                "tool_correctness": round(score, 3),
            })

        return pd.DataFrame(tool_rows)

    # All metric functions are defined independently above.
    metric_runners = {
        "faithfulness": (
            "Faithfulness",
            run_faithfulness,
        ),
        "answer_relevancy": (
            "Answer Relevancy",
            run_answer_relevancy,
        ),
        "context_precision": (
            "Context Precision",
            run_context_precision,
        ),
        "context_recall": (
            "Context Recall",
            run_context_recall,
        ),
        "answer_correctness": (
            "Answer Correctness",
            run_answer_correctness,
        ),
        "tool_correctness": (
            "Tool Correctness",
            run_tool_correctness,
        ),
    }

    selected_order = [
        key for key in metric_runners
        if key in selected_metrics
    ]

    with logfire.span(
        "🧪 Eval Phase 2 — Selected Metrics",
        total_samples=len(samples),
        selected_metrics=selected_order,
    ):

        for index, metric_key in enumerate(selected_order):
            metric_name, runner = metric_runners[metric_key]

            if status_cb:
                status_cb(
                    f"🧪 Exp {index + 1}/{len(selected_order)} — "
                    f"{metric_name} ({len(samples)} samples)..."
                )

            with logfire.span(
                f"🧪 {metric_name}",
                metric_key=metric_key,
            ):
                await _run_metric_safely(
                    metric_key,
                    metric_name,
                    runner(),
                    results,
                    failures,
                    status_cb,
                    on_update=on_update,
                )

            # Cooldown between LLM-based metrics only
            has_more_llm_metrics = any(
                key in llm_metrics
                for key in selected_order[index + 1:]
            )

            if (
                metric_key in llm_metrics
                and has_more_llm_metrics
            ):
                await _cooldown(
                    COOLDOWN_STANDARD,
                    metric_name,
                    status_cb,
                )

    # ── Final Evaluation Summary ───────────────────────────────
    results["failures"] = failures

    successful_count = sum(
        1 for key in all_metrics
        if key in results
    )

    failed_count = len(failures)

    if status_cb:
        if failed_count == 0:
            status_cb(
                f"✅ Evaluation finished: "
                f"{successful_count}/6 metrics successful."
            )
        else:
            status_cb(
                f"⚠️ Evaluation finished: "
                f"{successful_count}/6 metrics successful, "
                f"{failed_count} metrics failed."
            )

    logfire.info(
        "RAGAS evaluation finished",
        successful_metrics=successful_count,
        failed_metrics=failed_count,
        selected_metrics=selected_order,
        failures=failures,
    )

    if on_update:
        on_update(results)

    return results
