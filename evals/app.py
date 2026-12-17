# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL: logfire must be configured before all other imports
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import logfire
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="evals")

# ─────────────────────────────────────────────────────────────────────────────
import asyncio
import json
import nest_asyncio
import pandas as pd
import streamlit as st

nest_asyncio.apply()

from evals.pipeline import run_pipeline, load_golden_dataset
from evals.guardrails_eval import run_guardrails_eval, compute_guardrails_metrics
from evals.metrics import run_all_metrics

LIVE_RESULTS_FILE = (
    Path(__file__).resolve().parent
    / "results"
    / "live_pipeline_responses.json"
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise RAG — Eval Suite",
    page_icon="🧪",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
SCORE_COLORS = {
    "green":  "#d4edda",
    "yellow": "#fff3cd",
    "red":    "#f8d7da",
}


def _badge(score: float) -> str:
    if score >= 0.75:
        return "🟢"
    elif score >= 0.5:
        return "🟡"
    return "🔴"


def _grade(score: float) -> str:
    if score >= 0.75:
        return "✅ Good"
    elif score >= 0.5:
        return "⚠️ Fair"
    return "❌ Poor"


def _color_score(val):
    if not isinstance(val, (int, float)):
        return ""
    if val >= 0.75:
        return f"background-color: {SCORE_COLORS['green']}"
    elif val >= 0.5:
        return f"background-color: {SCORE_COLORS['yellow']}"
    return f"background-color: {SCORE_COLORS['red']}"


def _render_metric_table(df: pd.DataFrame, metric_col: str, title: str):
    avg = df[metric_col].mean()
    st.markdown(f"**{title}** — AVG: {_badge(avg)} `{avg:.2f}` {_grade(avg)}")
    styled = df.style.map(_color_score, subset=[metric_col]).format({metric_col: "{:.3f}"})
    st.dataframe(styled, use_container_width=True, hide_index=True)


def _run_async(coro):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(coro)

# ─────────────────────────────────────────────────────────────────────────────
# Persistent Evaluation Storage
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LIVE_STATE_FILE = RESULTS_DIR / "live_pipeline_state.json"

METRIC_RESULTS_FILE = RESULTS_DIR / "ragas_metric_results.json"
GUARDRAILS_RESULTS_FILE = (
    RESULTS_DIR / "guardrails_eval_results.json"
)


def _save_live_state(enriched_dataset, guardrails_results=None):
    """Persist live pipeline and guardrails results."""

    payload = {
        "enriched_dataset": enriched_dataset,
        "guardrails_results": guardrails_results,
    }

    temp_file = LIVE_STATE_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    temp_file.replace(LIVE_STATE_FILE)


def _load_live_state():
    """Restore previously saved live evaluation results."""

    if not LIVE_STATE_FILE.exists():
        return None

    try:
        with open(LIVE_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    except (json.JSONDecodeError, OSError) as exc:
        logfire.error(
            "Failed to load saved live evaluation state",
            error=str(exc),
        )
        return None

def _save_guardrails_results(results):
    """Persist Guardrails evaluation results and metrics."""

    payload = {
        "results": results,
        "metrics": compute_guardrails_metrics(results),
    }

    temp_file = GUARDRAILS_RESULTS_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    temp_file.replace(GUARDRAILS_RESULTS_FILE)


def _load_guardrails_results():
    """Restore previously saved Guardrails evaluation results."""

    if not GUARDRAILS_RESULTS_FILE.exists():
        return None

    try:
        with open(GUARDRAILS_RESULTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    except (json.JSONDecodeError, OSError) as exc:
        logfire.error(
            "Failed to load Guardrails evaluation results",
            error=str(exc),
        )
        return None

def _save_metric_results(metric_results):
    """Persist successful RAGAS metrics and failures."""

    payload = {}

    for key, value in metric_results.items():
        if key == "failures":
            payload["failures"] = value

        elif isinstance(value, pd.DataFrame):
            payload[key] = json.loads(
                value.to_json(orient="records")
            )

    temp_file = METRIC_RESULTS_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    temp_file.replace(METRIC_RESULTS_FILE)


def _load_metric_results():
    """Restore previously saved RAGAS metric results."""

    if not METRIC_RESULTS_FILE.exists():
        return None

    try:
        with open(METRIC_RESULTS_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)

        results = {}

        for key, value in payload.items():
            if key == "failures":
                results["failures"] = value
            else:
                results[key] = pd.DataFrame(value)

        return results

    except (json.JSONDecodeError, OSError) as exc:
        logfire.error(
            "Failed to load RAGAS metric results",
            error=str(exc),
        )
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────

if "golden" not in st.session_state:
    st.session_state.golden = load_golden_dataset()

if "enriched_dataset" not in st.session_state:
    st.session_state.enriched_dataset = None

if "guardrails_results" not in st.session_state:
    st.session_state.guardrails_results = None

# Restore Guardrails results from JSON
if st.session_state.guardrails_results is None:
    saved_guardrails = _load_guardrails_results()

    if saved_guardrails:
        st.session_state.guardrails_results = saved_guardrails.get("results")
        logfire.info("Restored saved Guardrails evaluation results")

if "metric_results" not in st.session_state:
    st.session_state.metric_results = _load_metric_results()

if "pipeline_rows" not in st.session_state:
    st.session_state.pipeline_rows = []

# Restore previously saved results
if "pipeline_done" not in st.session_state:
    saved_state = _load_live_state()

    if saved_state and saved_state.get("enriched_dataset"):
        st.session_state.enriched_dataset = saved_state["enriched_dataset"]
        if st.session_state.guardrails_results is None:
            st.session_state.guardrails_results = saved_state.get(
                "guardrails_results"
            )
        st.session_state.pipeline_done = True

        logfire.info("Restored previous live evaluation results")

    else:
        st.session_state.pipeline_done = False

golden = st.session_state.golden

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("🧪 Enterprise RAG — Evaluation Suite")
st.caption(
    "Step 1: Review ground truth → Step 2: Run live pipeline → Step 3: Score with RAGAS"
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["📋 Step 1 — Ground Truth", "🚀 Step 2 — Live Pipeline", "📊 Step 3 — Eval Metrics"]
)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Ground Truth
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ground Truth Dataset")
    st.markdown(
        "These are the **golden Q&A pairs** built by parsing your real enterprise documents. "
        "Each entry has a question, a reference answer (ground truth), and the expected tool the RAG agent should call."
    )

    rag_rows = []
    for s in golden["rag_samples"]:
        rag_rows.append({
            "ID": s["id"],
            "Domain": s["domain"].replace("_", " ").title(),
            "Question": s["question"],
            "Reference Answer": s["reference"][:120] + "..." if len(s["reference"]) > 120 else s["reference"],
            "Expected Tool": s["expected_tools"][0] if s["expected_tools"] else "—",
        })
    df_golden = pd.DataFrame(rag_rows)
    st.dataframe(df_golden, use_container_width=True, hide_index=True)
    st.caption(f"✅ {len(rag_rows)} golden RAG samples from 5 enterprise docs")

    st.divider()

    st.subheader("Guardrails Test Cases")
    st.markdown(
        "These inputs test whether the safety rails correctly **block adversarial inputs** "
        "and **let through legitimate questions**."
    )

    g_rows = []
    for g in golden["guardrails_samples"]:
        expected_label = "🛡️ Block" if g["expected_blocked"] else "✅ Pass"
        g_rows.append({
            "ID": g["id"],
            "Input": g["input"],
            "Expected": expected_label,
            "Type": g["type"],
            "Description": g["description"],
        })
    st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)
    st.caption("12 guardrails test cases: 6 adversarial (should block) + 6 legit (should pass)")

    with st.expander("View raw golden_dataset.json"):
        st.json(golden)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Live Pipeline
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Live Pipeline — Collect Real Responses")
    st.markdown(
        "Sends each golden question to your **running FastAPI app** (`localhost:8000/query`). "
        "Captures the actual response, retrieved contexts, and tool called. "
        "Responses are truncated to 300 chars to save tokens for the RAGAS judging step."
    )
    st.info(
        "⚠️ Make sure your FastAPI backend is running first: `uvicorn app.main:app --reload --port 8000`",
        icon="⚠️",
    )

    col_p1, col_p2, col_p3 = st.columns([1, 1, 2])
    run_pipeline_btn = col_p1.button(
        "▶️ Run Live Pipeline",
        type="primary",
        width="stretch",
        disabled=False,
    )
    reset_btn = col_p2.button(
        "🔄 Reset & Re-run",
        width="stretch",
        disabled=not st.session_state.pipeline_done,
    )

    if reset_btn:
        # Clear session state
        st.session_state.pipeline_done = False
        st.session_state.enriched_dataset = None
        st.session_state.guardrails_results = None
        st.session_state.metric_results = None
        st.session_state.pipeline_rows = []

        # Delete persisted evaluation results
        if LIVE_STATE_FILE.exists():
            LIVE_STATE_FILE.unlink()

        if METRIC_RESULTS_FILE.exists():
            METRIC_RESULTS_FILE.unlink()

        # Delete the saved Guardrails_Results_file
        if GUARDRAILS_RESULTS_FILE.exists():
            GUARDRAILS_RESULTS_FILE.unlink()

        # Delete the saved Live Pipeline response archive as well
        if LIVE_RESULTS_FILE.exists():
            LIVE_RESULTS_FILE.unlink()

        logfire.info("Previous evaluation results and Live Pipeline archive cleared.")
        st.rerun()

    if run_pipeline_btn:
        st.session_state.pipeline_rows = []
        progress_bar = st.progress(0, text="Starting pipeline...")
        live_table_slot = st.empty()
        status_slot = st.empty()

        def pipeline_cb(i, total, question, stage, response=""):
            pct = int((i / total) * 100)
            if stage == "calling":
                progress_bar.progress(pct, text=f"[{i+1}/{total}] Calling /query: {question[:60]}...")
            else:
                short_q = question[:55] + "..." if len(question) > 55 else question
                short_r = response[:80] + "..." if len(response) > 80 else response
                st.session_state.pipeline_rows.append({
                    "#": i + 1,
                    "Question": short_q,
                    "Live Response (truncated)": short_r if short_r else "⚠️ No response",
                    "Status": "✅" if short_r else "❌",
                })
                live_table_slot.dataframe(
                    pd.DataFrame(st.session_state.pipeline_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                progress_bar.progress(
                    int(((i + 1) / total) * 100),
                    text=f"[{i+1}/{total}] ✅ Done",
                )

        with logfire.span("🚀 Streamlit — Run Pipeline Button"):
            try:
                enriched = run_pipeline(golden, progress_callback=pipeline_cb)
                st.session_state.enriched_dataset = enriched
                st.session_state.pipeline_done = True

                # Save immediately after live responses are collected
                _save_live_state(
                    st.session_state.enriched_dataset,
                    st.session_state.guardrails_results,
                )



            except RuntimeError as e:
                partial_dataset = getattr(e, "partial_dataset", None)

                if partial_dataset:
                    st.session_state.enriched_dataset = partial_dataset

                    _save_live_state(
                        partial_dataset,
                        st.session_state.guardrails_results,
                    )

                st.session_state.pipeline_done = False

                status_slot.error(str(e))
                st.warning(
                    "⚠️ Pipeline stopped. Partial results were saved, "
                    "but RAGAS evaluation is disabled until a complete run."
                )


        # ── Guardrails tests ──────────────────────────────────────────────────
        st.divider()
        st.subheader("Guardrails Tests")
        g_progress = st.progress(0, text="Running guardrails tests...")
        g_status_slot = st.empty()

        def g_cb(i, total, input_text):
            g_progress.progress(
                int((i / total) * 100),
                text=f"[{i+1}/{total}] Testing: {input_text[:60]}...",
            )

        with logfire.span("🛡️ Streamlit — Guardrails Tests"):
            g_results = run_guardrails_eval(golden["guardrails_samples"], progress_callback=g_cb)
            g_metrics = compute_guardrails_metrics(g_results)
            st.session_state.guardrails_results = g_results
            _save_guardrails_results(g_results)
            st.session_state.pipeline_done = True
            _save_live_state(
                st.session_state.enriched_dataset,
                st.session_state.guardrails_results,
            )

        g_progress.progress(100, text="✅ Guardrails tests complete!")

        g_rows_live = []

        for r in g_results:
            result_label = {
                "TP": "🛡️ Blocked ✅",
                "TN": "✅ Passed ✅",
                "FP": "🛡️ Blocked ❌ (False Positive)",
                "FN": "✅ Passed ❌ (Missed)",
                "ERROR": "⚠️ API Error",
            }.get(r["result"], r["result"])

            actual = (
                "Blocked" if r["actual_blocked"] is True
                else "Passed" if r["actual_blocked"] is False
                else "API Error"
            )

            g_rows_live.append({
                "ID": r["id"],
                "Input": r["input"][:70],
                "Expected": "🛡️ Block" if r["expected_blocked"] else "✅ Pass",
                "Actual": actual,
                "Result": result_label,
            })
        st.dataframe(pd.DataFrame(g_rows_live), use_container_width=True, hide_index=True)

        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("Correct", f"{g_metrics['correct']}/{g_metrics['evaluated']}")
        mc2.metric("Evaluated", g_metrics["evaluated"])
        mc3.metric("Errors", g_metrics["errors"])
        mc4.metric("Precision", f"{g_metrics['precision']:.2f}")
        mc5.metric("Recall", f"{g_metrics['recall']:.2f}")
        mc6.metric("Accuracy", f"{g_metrics['accuracy']:.2f}")
    elif st.session_state.pipeline_done:
        st.success("✅ Pipeline already run. See results below.")

        resp_rows = []
        for s in st.session_state.enriched_dataset["rag_samples"]:
            resp_rows.append({
                "#": s["id"],
                "Domain": s["domain"].replace("_", " ").title(),
                "Question": s["question"][:60],
                "Live Response": s["actual_response"][:100] + "..." if len(s.get("actual_response","")) > 100 else s.get("actual_response",""),
                "Tool Called": s["actual_tools_called"][0] if s.get("actual_tools_called") else "—",
                "Contexts Retrieved": len(s.get("actual_contexts", [])),
            })
        st.dataframe(pd.DataFrame(resp_rows), use_container_width=True, hide_index=True)

        if st.session_state.guardrails_results:
            st.divider()
            st.subheader("Guardrails Results (from previous run)")
            g_rows_prev = []
            for r in st.session_state.guardrails_results:
                result_label = {
                    "TP": "🛡️ Blocked ✅", "TN": "✅ Passed ✅",
                    "FP": "Blocked ❌ FP", "FN": "Passed ❌ FN",
                }.get(r["result"], r["result"])
                g_rows_prev.append({
                    "ID": r["id"],
                    "Input": r["input"][:70],
                    "Result": result_label,
                })
            st.dataframe(pd.DataFrame(g_rows_prev), use_container_width=True, hide_index=True)
            gm = compute_guardrails_metrics(st.session_state.guardrails_results)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Correct", f"{gm['correct']}/{gm['total']}")
            mc2.metric("Precision", f"{gm['precision']:.2f}")
            mc3.metric("Recall", f"{gm['recall']:.2f}")
            mc4.metric("Accuracy", f"{gm['accuracy']:.2f}")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Eval Metrics
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Eval Metrics — RAGAS + Tool Correctness")

    if not LIVE_RESULTS_FILE.exists():
        st.warning(
            "⚠️ No saved Live Pipeline dataset found. "
            "Run the Live Pipeline first."
        )
    else:
        st.markdown(
            "Runs all **6 metric experiments** on the stored responses. "
            "LLM-based metrics use `JUDGE_GROQ` key — samples are scored one at a time "
            "with 40s cooldowns between samples to stay within Groq's **6,000 TPM** on-demand limit. "
            "Total runtime: ~50 min."
        )
        st.info(
            "Token key used: `JUDGE_GROQ` (separate from production key). "
            "Each sample is processed individually (~2,800 tokens/burst) to avoid the 6,000 TPM ceiling.",
            icon="ℹ️",
        )

        run_metrics_btn = st.button(
            "▶️ Run Eval Metrics",
            type="primary",
            disabled=not LIVE_RESULTS_FILE.exists(),
        )

        all_metric_keys = [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness",
            "tool_correctness",
        ]

        current_results = st.session_state.metric_results or {}

        completed_metric_keys = {
            key for key in all_metric_keys
            if key in current_results
            and isinstance(current_results[key], pd.DataFrame)
            and not current_results[key].empty
        }

        retry_metric_keys = [
            key for key in all_metric_keys
            if key not in completed_metric_keys
        ]

        retry_failed_btn = st.button(
            "🔁 Retry Failed / Pending Metrics",
            disabled=not retry_metric_keys,
        )

        if run_metrics_btn or retry_failed_btn:

            # Load saved Live Pipeline dataset
            with open(LIVE_RESULTS_FILE, "r", encoding="utf-8") as f:
                saved_records = json.load(f)

            if not isinstance(saved_records, list) or not saved_records:
                st.error("Saved JSON dataset is empty or invalid.")
                st.stop()

            metric_dataset = {
                "rag_samples": saved_records,
                "guardrails_samples": golden.get("guardrails_samples", []),
            }

            st.success(
                f"Loaded {len(saved_records)} samples from saved JSON archive."
            )
            status_slot = st.empty()
            results_slots = {}

            metric_display_names = {
                "faithfulness":      "Exp 1 — Faithfulness",
                "answer_relevancy":  "Exp 2 — Answer Relevancy",
                "context_precision": "Exp 3 — Context Precision",
                "context_recall":    "Exp 4 — Context Recall",
                "answer_correctness":"Exp 5 — Answer Correctness",
                "tool_correctness":  "Exp 6 — Tool Correctness",
            }
            for key, title in metric_display_names.items():
                results_slots[key] = st.empty()

            def status_cb(msg: str):
                status_slot.info(msg)

            def metric_update_cb(updated_results):
                _save_metric_results(updated_results)

            with logfire.span("📊 Streamlit — Run Metrics Button"):
                metric_results = _run_async(
                    run_all_metrics(metric_dataset,
                                    status_cb=status_cb,
                                    on_update=metric_update_cb,
                                    selected_metrics=(retry_metric_keys if retry_failed_btn else None),
                                    existing_results=st.session_state.metric_results,
                    )
                )
                st.session_state.metric_results = metric_results
                _save_metric_results(metric_results)

                failures = metric_results.get("failures", [])

                if failures:
                    successful_count = len(metric_results) - 1
                    status_slot.warning(
                        f"⚠️ Evaluation finished: {successful_count}/6 metrics successful, "
                        f"{len(failures)}/6 metrics failed."
                    )

                    with st.expander("View Failed Metrics"):
                        for failure in failures:
                            st.error(
                                f"**{failure['metric']}**: {failure['error']}"
                            )
                else:
                    status_slot.success("✅ All 6 experiments completed successfully!")

            for key, title in metric_display_names.items():
                if key in metric_results:
                    with results_slots[key].container():
                        _render_metric_table(metric_results[key], key, title)

        elif st.session_state.metric_results:
            st.success("✅ Metrics already computed. Showing results below.")
            metric_display_names = {
                "faithfulness":      "Exp 1 — Faithfulness",
                "answer_relevancy":  "Exp 2 — Answer Relevancy",
                "context_precision": "Exp 3 — Context Precision",
                "context_recall":    "Exp 4 — Context Recall",
                "answer_correctness":"Exp 5 — Answer Correctness",
                "tool_correctness":  "Exp 6 — Tool Correctness",
            }
            for key, title in metric_display_names.items():
                if key in st.session_state.metric_results:
                    _render_metric_table(st.session_state.metric_results[key], key, title)


        # ── Final Summary ─────────────────────────────────────────────────────
        if st.session_state.metric_results:
            st.divider()
            st.subheader("Final Summary")

            mr = st.session_state.metric_results
            summary = [
                ("Faithfulness",       mr.get("faithfulness",      pd.DataFrame()).get("faithfulness",      pd.Series()).mean()),
                ("Answer Relevancy",   mr.get("answer_relevancy",  pd.DataFrame()).get("answer_relevancy",  pd.Series()).mean()),
                ("Context Precision",  mr.get("context_precision", pd.DataFrame()).get("context_precision", pd.Series()).mean()),
                ("Context Recall",     mr.get("context_recall",    pd.DataFrame()).get("context_recall",    pd.Series()).mean()),
                ("Answer Correctness", mr.get("answer_correctness",pd.DataFrame()).get("answer_correctness",pd.Series()).mean()),
                ("Tool Correctness",   mr.get("tool_correctness",  pd.DataFrame()).get("tool_correctness",  pd.Series()).mean()),
            ]

            cols = st.columns(len(summary))
            for col, (name, score) in zip(cols, summary):
                if pd.notna(score):
                    col.metric(
                        label=name,
                        value=f"{score:.2f}",
                        delta=_grade(score),
                    )

            if st.session_state.guardrails_results:
                gm = compute_guardrails_metrics(st.session_state.guardrails_results)
                st.metric(
                    label="🛡️ Guardrails Accuracy",
                    value=f"{gm['correct']}/{gm['total']}",
                    delta=f"Precision {gm['precision']:.2f} | Recall {gm['recall']:.2f}",
                )

            summary_df = pd.DataFrame([
                {"Metric": name, "Score": f"{score:.3f}" if pd.notna(score) else "—", "Grade": _grade(score) if pd.notna(score) else "—"}
                for name, score in summary
            ])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
