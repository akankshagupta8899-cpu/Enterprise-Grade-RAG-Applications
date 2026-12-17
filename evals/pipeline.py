"""
Phase 1 — Live Pipeline.
Calls the running FastAPI /query endpoint for each golden sample.
Captures: actual_response (truncated to 300 chars), actual_contexts (from sources),
and actual_tools_called (detected from thought_process).
"""

from pathlib import Path
import json
import time
import copy
import json
import os
import requests
import logfire

API_URL = "http://localhost:8000/query"
RESPONSE_TRUNCATE = 2000
DELAY_BETWEEN_CALLS = 10   # seconds — stays within Groq RPM on the main key
REQUEST_TIMEOUT = 300      # seconds — guardrails + LangGraph + Groq can take >60s




def detect_tool(thought_process: list) -> str:
    """
    Maps the thought_process list from /query response to a tool name.
    Planner sets:  'Intent: Technical' + 'Search Term: ...' → retrieve_documents
                   'Intent: Conversational/Memory'           → direct_answer
    main.py sets:  'Intent: Guardrails Fired'                → guardrails
    """
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: technical" in joined or "search term:" in joined or "context retrieved" in joined:
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def run_pipeline(golden_dataset: dict, progress_callback=None) -> dict:
    """
    Enriches each rag_sample in golden_dataset with live API results.
    Returns a deep copy with actual_response, actual_contexts, actual_tools_called filled.
    progress_callback(i, total, question, stage, response="") is called per step.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)

    # ── Live Pipeline JSON Archive ──────────────────────────────
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    results_file = results_dir / "live_pipeline_responses.json"
    live_records = []

    def save_live_records():
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(
                live_records,
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]

            if progress_callback:
                progress_callback(i, n, question, "calling")

            with logfire.span(
                f"📤 Live Query {i + 1}/{n}",
                question=question[:80],
                domain=sample.get("domain", ""),
            ):
                raw_answer = ""
                thought_process = []
                sources = []
                raw_api_response = {}

                try:
                    resp = requests.post(
                        API_URL,
                        json={"q": question, "thread_id": f"eval_run_{i}"},
                        timeout=REQUEST_TIMEOUT,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    raw_answer = data.get("answer") or ""
                    thought_process = data.get("thought_process") or []
                    sources = data.get("sources") or []
                    raw_api_response = data

                    # RAGAS DATA DIAGNOSTIC
                    logfire.info(
                        "RAGAS DATA DIAGNOSTIC",
                        answer_length=len(raw_answer),
                        answer_preview=raw_answer[:300],
                        sources_type=str(type(sources)),
                        first_source_type=str(type(sources[0])) if sources else "empty",
                        first_source=str(sources[0])[:1000] if sources else "empty",
                        source_count=len(sources),
                    )

                    # NEW: Full context diagnostic
                    logfire.info(
                        "RAGAS FULL CONTEXT DIAGNOSTIC",
                        question=question,
                        answer=raw_answer,
                        all_sources="\n\n".join(sources[:5]),
                        source_count=len(sources),
                    )

                    sample["actual_response"] = raw_answer[:RESPONSE_TRUNCATE]
                    sample["actual_contexts"] = sources[:5]
                    sample["actual_tools_called"] = [detect_tool(thought_process)]

                    logfire.info(
                        "✅ Response captured",
                        tool=sample["actual_tools_called"][0],
                        response_chars=len(raw_answer),
                        context_chunks=len(sources),
                    )

                except requests.exceptions.ConnectionError:
                    logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]

                except requests.exceptions.Timeout as e:
                    logfire.error(
                        "❌ Live query timed out",
                        question=question[:80],
                        error=str(e),
                    )
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    error = RuntimeError(
                        f"Live Pipeline stopped because query {i + 1}/{n} timed out."
                    )
                    error.partial_dataset = dataset
                    record = copy.deepcopy(sample)
                    record["actual_response"] = ""
                    record["actual_contexts"] = []
                    record["actual_tools_called"] = ["unknown"]
                    record["raw_api_response"] = {}
                    record["error"] = str(e)

                    live_records.append(record)
                    save_live_records()
                    raise error from e

                except Exception as e:
                    logfire.error(f"❌ Query failed: {e}")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]

            # ── Save complete sample response ───────────────────
            record = copy.deepcopy(sample)

            # Preserve full response and all retrieved contexts
            record["actual_response"] = raw_answer if "raw_answer" in locals() else ""
            record["actual_contexts"] = sources if "sources" in locals() else []
            record["actual_tools_called"] = sample.get(
                "actual_tools_called", ["unknown"]
            )

            # Preserve complete original FastAPI response
            record["raw_api_response"] = (
                raw_api_response if "raw_api_response" in locals() else {}
            )

            live_records.append(record)
            save_live_records()

            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return dataset


def save_results(dataset: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(dataset, f, indent=2)


def load_golden_dataset() -> dict:
    golden_path = os.path.join(
        os.path.dirname(__file__),
        "golden_dataset.json"
    )

    with open(golden_path, "r", encoding="utf-8") as f:
        return json.load(f)
