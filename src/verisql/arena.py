"""Tier 1 Interactive Terminal Arena: VeriSQL-3B (Ollama GGUF) vs Vanilla 8B Rival on live SQLite."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from verisql.data.build_bundle import build_synthetic_smoke_bundle
from verisql.prompts import build_chat_messages, parse_completion, serialize_sqlite_schema
from verisql.verifier.sandbox import ExecutionResult, execute_sql_safe, inspect_sql_ast

console = Console()

PRESET_QUESTIONS = [
    "Which employees have logged more than 150 total hours across all projects? Return their full names and total hours.",
    "Find the names of employees who work on at least one project belonging to a different department than their own.",
    "Find the department with the highest ratio of total project cost to department budget.",
]


def _query_ollama(model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    t0 = time.monotonic()
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 512},
            },
        )
        resp.raise_for_status()
        text = resp.json()["message"]["content"]
    return text, (time.monotonic() - t0) * 1000.0


def _query_openai(model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    base_url = os.environ.get("RIVAL_API_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    api_key = os.environ.get("RIVAL_API_KEY", "")
    if not api_key:
        raise RuntimeError("RIVAL_API_KEY is not set.")
    t0 = time.monotonic()
    with httpx.Client(
        timeout=90.0,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    ) as client:
        resp = client.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 512,
            },
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
    return text, (time.monotonic() - t0) * 1000.0


def _format_result_panel(
    title: str,
    border_style: str,
    raw_output: str,
    latency_ms: float,
    db_path: Path,
    allowed_tables: list[str],
) -> Panel:
    parsed = parse_completion(raw_output)
    ast_info = inspect_sql_ast(parsed.sql, allowed_tables=allowed_tables)
    exec_res: ExecutionResult | None = None
    if parsed.sql and ast_info.is_read_only:
        exec_res = execute_sql_safe(db_path, parsed.sql)

    lines: list[str] = [
        f"[bold]Latency:[/bold] {latency_ms:.0f} ms | [bold]Format:[/bold] {'PASS' if parsed.strict_format_ok else 'LOOSE'} | [bold]Schema Grounded:[/bold] {'YES' if ast_info.all_tables_exist else 'NO'}",
    ]
    if parsed.think_text:
        snippet = parsed.think_text[:280] + ("..." if len(parsed.think_text) > 280 else "")
        lines.append(f"\n[dim]<think> {snippet} </think>[/dim]")
    lines.append(f"\n[bold yellow]SQL:[/bold yellow]\n{parsed.sql or '(none extracted)'}")

    if exec_res is None:
        lines.append(f"\n[bold red]Sandbox Blocked:[/bold red] {ast_info.error or 'No read-only SQL'}")
    elif not exec_res.ok:
        lines.append(f"\n[bold red]SQLite Error:[/bold red] {exec_res.error}")
    else:
        lines.append(
            f"\n[bold green]Execution OK[/bold green] ({exec_res.row_count} rows, {exec_res.elapsed_ms:.1f} ms, {exec_res.vm_steps:,} VM steps)"
        )
        preview = exec_res.rows[:6]
        for row in preview:
            lines.append("  " + " | ".join(str(c) for c in row))
        if exec_res.row_count > 6:
            lines.append(f"  ... (+{exec_res.row_count - 6} more rows)")

    return Panel("\n".join(lines), title=title, border_style=border_style, expand=True)


def run_arena(
    db_path: Path | None = None,
    specialist_model: str = "verisql-3b",
    rival_model: str = "llama-3.1-8b-instant",
    rival_backend: str = "openai",
) -> None:
    if db_path is None:
        default_smoke_db = Path("data/smoke_bundle/databases/synthetic/company_ops/company_ops.sqlite")
        if not default_smoke_db.exists():
            console.print("[cyan]Bootstrapping offline company_ops.sqlite demo database...[/cyan]")
            build_synthetic_smoke_bundle(Path("data/smoke_bundle"))
        db_path = default_smoke_db

    schema_text, allowed_tables = serialize_sqlite_schema(db_path, sample_rows=2)
    console.print(Panel(schema_text, title=f"Live SQLite DB: {db_path.name}", border_style="blue"))

    presets = Table(title="Quick Challenge Prompts (enter 1-3 or type your own question)")
    presets.add_column("#", style="bold cyan", width=3)
    presets.add_column("Question")
    for idx, q in enumerate(PRESET_QUESTIONS, start=1):
        presets.add_row(str(idx), q)
    console.print(presets)

    while True:
        raw_q = Prompt.ask("\n[bold green]Ask SQLite[/bold green] (1-3, custom question, or 'q' to quit)").strip()
        if raw_q.lower() in ("q", "quit", "exit"):
            break
        if raw_q in ("1", "2", "3"):
            question = PRESET_QUESTIONS[int(raw_q) - 1]
        else:
            question = raw_q

        messages = build_chat_messages(schema_text=schema_text, question=question)
        panels: list[Any] = []

        try:
            spec_out, spec_ms = _query_ollama(specialist_model, messages)
            panels.append(
                _format_result_panel(
                    f"VeriSQL-3B Specialist ({specialist_model})",
                    "green",
                    spec_out,
                    spec_ms,
                    db_path,
                    allowed_tables,
                )
            )
        except Exception as exc:
            panels.append(
                Panel(f"[red]Ollama error: {exc}[/red]\nRun: ollama create {specialist_model} -f outputs/gguf/Modelfile", title="VeriSQL-3B", border_style="red")
            )

        try:
            if rival_backend == "ollama":
                rival_out, rival_ms = _query_ollama(rival_model, messages)
            else:
                rival_out, rival_ms = _query_openai(rival_model, messages)
            panels.append(
                _format_result_panel(
                    f"Vanilla 8B Rival ({rival_model})",
                    "magenta",
                    rival_out,
                    rival_ms,
                    db_path,
                    allowed_tables,
                )
            )
        except Exception as exc:
            panels.append(
                Panel(f"[yellow]Rival skipped/error: {exc}[/yellow]\nSet RIVAL_API_KEY or pass --rival-backend ollama", title=f"8B Rival ({rival_model})", border_style="yellow")
            )

        console.print(Columns(panels, equal=True, expand=True))
