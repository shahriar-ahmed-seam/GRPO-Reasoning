"""Tier 2 Show-Off Demo: Hugging Face Space Side-by-Side Arena (VeriSQL-3B vs Vanilla 8B)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import gradio as gr
import httpx

from verisql.data.build_bundle import build_synthetic_smoke_bundle
from verisql.prompts import build_chat_messages, parse_completion, serialize_sqlite_schema
from verisql.verifier.sandbox import execute_sql_safe, inspect_sql_ast

DEMO_DB = Path("data/smoke_bundle/databases/synthetic/company_ops/company_ops.sqlite")
if not DEMO_DB.exists():
    build_synthetic_smoke_bundle(Path("data/smoke_bundle"))

SCHEMA_TEXT, ALLOWED_TABLES = serialize_sqlite_schema(DEMO_DB, sample_rows=2)

PRESETS = [
    "Which employees have logged more than 150 total hours across all projects? Return their full names and total hours.",
    "Find the names of employees who work on at least one project belonging to a different department than their own.",
    "Return the total active project cost per region for regions whose total active project cost exceeds 300000.",
    "Find the department with the highest ratio of total project cost to department budget.",
]


def _call_openai_compat(base_url: str, api_key: str, model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    t0 = time.monotonic()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    with httpx.Client(timeout=90.0, headers=headers) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 512},
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
    return text, (time.monotonic() - t0) * 1000.0


def _evaluate_candidate(raw_text: str, latency_ms: float) -> tuple[str, str, list[list[Any]]]:
    parsed = parse_completion(raw_text)
    ast_info = inspect_sql_ast(parsed.sql, allowed_tables=ALLOWED_TABLES)
    status_parts = [f"Latency: {latency_ms:.0f} ms", f"Format: {'Strict' if parsed.strict_format_ok else 'Loose'}"]

    if not parsed.sql or not ast_info.is_read_only:
        return (
            f"BLOCKED ({' | '.join(status_parts)}) — {ast_info.error or 'No read-only SQL'}",
            f"### Reasoning\n{parsed.think_text or '_None_'}\n\n### SQL\n```sql\n{parsed.sql}\n```",
            [],
        )

    res = execute_sql_safe(DEMO_DB, parsed.sql)
    if not res.ok:
        return (
            f"SQLITE ERROR ({' | '.join(status_parts)}) — {res.error}",
            f"### Reasoning\n{parsed.think_text or '_None_'}\n\n### SQL\n```sql\n{parsed.sql}\n```",
            [],
        )

    return (
        f"EXECUTION OK ({' | '.join(status_parts)} | {res.row_count} rows | {res.vm_steps:,} VM steps)",
        f"### Reasoning\n{parsed.think_text or '_None_'}\n\n### SQL\n```sql\n{parsed.sql}\n```",
        [list(r) for r in res.rows[:25]],
    )


def compare_models(question: str, evidence: str) -> tuple[str, str, list[list[Any]], str, str, list[list[Any]]]:
    messages = build_chat_messages(SCHEMA_TEXT, question, evidence)

    spec_url = os.environ.get("VERISQL_API_BASE_URL", "http://127.0.0.1:11434/v1")
    spec_key = os.environ.get("VERISQL_API_KEY", "ollama")
    spec_model = os.environ.get("VERISQL_MODEL_NAME", "verisql-3b")

    rival_url = os.environ.get("RIVAL_API_BASE_URL", "https://api.groq.com/openai/v1")
    rival_key = os.environ.get("RIVAL_API_KEY", "")
    rival_model = os.environ.get("RIVAL_MODEL_NAME", "llama-3.1-8b-instant")

    try:
        spec_raw, spec_ms = _call_openai_compat(spec_url, spec_key, spec_model, messages)
        spec_status, spec_md, spec_rows = _evaluate_candidate(spec_raw, spec_ms)
    except Exception as exc:
        spec_status, spec_md, spec_rows = f"Error: {exc}", "_Configure VERISQL_API_BASE_URL / Ollama_", []

    try:
        rival_raw, rival_ms = _call_openai_compat(rival_url, rival_key, rival_model, messages)
        rival_status, rival_md, rival_rows = _evaluate_candidate(rival_raw, rival_ms)
    except Exception as exc:
        rival_status, rival_md, rival_rows = f"Error: {exc}", "_Configure RIVAL_API_KEY_", []

    return spec_status, spec_md, spec_rows, rival_status, rival_md, rival_rows


with gr.Blocks(title="VeriSQL-3B vs Vanilla 8B — Live SQLite Arena") as demo:
    gr.Markdown(
        "# VeriSQL-3B (GRPO) vs. Vanilla 8B — Live SQLite Execution Arena\n"
        "Compare a **3B execution-verified GRPO specialist** (**64.4% Spider / 29.0% Zero-Shot BIRD**) "
        "against vanilla **8B models** (**Llama-3.1-8B: 46.8% Spider / 20.7% BIRD**) on real multi-join SQLite queries."
    )
    with gr.Tabs():
        with gr.Tab("Live SQLite Side-by-Side Arena"):
            with gr.Accordion("Inspect Live SQLite Schema (company_ops.sqlite)", open=False):
                gr.Code(SCHEMA_TEXT, language="sql")

            q_box = gr.Textbox(label="Natural Language Question", value=PRESETS[1], lines=2)
            ev_box = gr.Textbox(label="Optional Domain Evidence", placeholder="e.g., Cost ratio = SUM(cost) / budget")
            gr.Examples(examples=[[p, ""] for p in PRESETS], inputs=[q_box, ev_box])
            run_btn = gr.Button("Run Side-by-Side Execution", variant="primary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("## VeriSQL-3B (Dr.GRPO Specialist)")
                    spec_status = gr.Textbox(label="Sandbox Verification Status", interactive=False)
                    spec_md = gr.Markdown()
                    spec_table = gr.Dataframe(label="Live SQLite Result Rows")
                with gr.Column():
                    gr.Markdown("## Vanilla 8B Baseline")
                    rival_status = gr.Textbox(label="Sandbox Verification Status", interactive=False)
                    rival_md = gr.Markdown()
                    rival_table = gr.Dataframe(label="Live SQLite Result Rows")

            run_btn.click(
                fn=compare_models,
                inputs=[q_box, ev_box],
                outputs=[spec_status, spec_md, spec_table, rival_status, rival_md, rival_table],
            )

        with gr.Tab("Held-Out Benchmark Results (1,360 Queries)"):
            gr.Markdown(
                "### Spider-Dev (1,026 Unseen Queries) & BIRD Mini-Dev (334 Zero-Shot OOD Schemas)\n"
                "| Model / Run | Spider EX@1 | BIRD OOD EX@1 | BIRD Challenging | Median Latency |\n"
                "| :--- | :---: | :---: | :---: | :---: |\n"
                "| **Run1-SFT-3B** | **72.1%** | 24.6% | 8.2% | **274 ms** |\n"
                "| **Run4-DrGRPO-Shaped-3B** | **64.4%** | **29.0%** | **15.1%** | 445 ms |\n"
                "| **Run3-GRPO-Sparse-3B** | 62.1% | 27.8% | 15.1% | 429 ms |\n"
                "| **Run5-DAPO-HighKL-3B** | 56.2% | 23.6% | 8.2% | 604 ms |\n"
                "| Base-Qwen2.5-Coder-3B | 54.4% | 23.1% | 11.0% | 341 ms |\n"
                "| **Run2-DPO-3B** | 53.1% | 21.9% | 16.4% | 588 ms |\n"
                "| Vanilla-Qwen2.5-7B | 65.6% | 33.8% | 15.1% | 1,976 ms |\n"
                "| Vanilla-Llama-3.1-8B | 46.8% | 20.7% | 12.3% | 4,323 ms |"
            )

if __name__ == "__main__":
    demo.launch()
