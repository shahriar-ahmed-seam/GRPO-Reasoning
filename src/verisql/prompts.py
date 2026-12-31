"""Prompt construction, compact SQLite schema serialization, and strict response parsing."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = """You are VeriSQL, an expert SQLite Text-to-SQL reasoning engine.
Given a SQLite database schema, sample rows, optional domain evidence, and a natural language question:
1. Reason step-by-step inside <think>...</think> tags about which tables, join keys, filters, NULL handling, aggregations, and ordering are required.
2. Output a single valid, read-only SQLite SELECT (or WITH ... SELECT) query inside <sql>...</sql> tags.
3. Do not include any markdown code fences or prose outside the <think> and <sql> tags."""

_FULL_RESPONSE_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<sql>(?P<sql>.*?)</sql>\s*$",
    re.DOTALL,
)
_LOOSE_SQL_RE = re.compile(r"<sql>(?P<sql>.*?)</sql>", re.DOTALL | re.IGNORECASE)
_FENCE_SQL_RE = re.compile(r"```(?:sql)?\s*(?P<sql>.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedCompletion:
    strict_format_ok: bool
    think_text: str
    sql: str
    has_trailing_or_extra_text: bool


def parse_completion(text: str) -> ParsedCompletion:
    """Strictly validate <think>...</think>\\n<sql>...</sql> and extract SQL."""
    raw = (text or "").strip()
    match = _FULL_RESPONSE_RE.match(raw)
    if match:
        think_text = match.group("think").strip()
        sql_text = _clean_sql_block(match.group("sql"))
        valid = bool(think_text) and bool(sql_text) and "<sql>" not in think_text and "</think>" not in sql_text
        return ParsedCompletion(
            strict_format_ok=valid,
            think_text=think_text,
            sql=sql_text,
            has_trailing_or_extra_text=False,
        )

    # Fallback extraction for evaluation of vanilla 8B baselines or malformed completions
    loose_match = _LOOSE_SQL_RE.search(raw)
    if loose_match:
        return ParsedCompletion(
            strict_format_ok=False,
            think_text="",
            sql=_clean_sql_block(loose_match.group("sql")),
            has_trailing_or_extra_text=True,
        )

    fence_match = _FENCE_SQL_RE.search(raw)
    if fence_match:
        return ParsedCompletion(
            strict_format_ok=False,
            think_text="",
            sql=_clean_sql_block(fence_match.group("sql")),
            has_trailing_or_extra_text=True,
        )

    return ParsedCompletion(
        strict_format_ok=False,
        think_text="",
        sql=_clean_sql_block(raw) if raw.upper().startswith(("SELECT", "WITH")) else "",
        has_trailing_or_extra_text=True,
    )


def _clean_sql_block(sql: str) -> str:
    cleaned = sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _truncate_cell(val: Any, max_chars: int = 48) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bytes):
        return f"<BLOB:{len(val)}B>"
    text = str(val).replace("\n", " ").replace("\r", " ").strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def serialize_sqlite_schema(
    db_path: str | Path,
    sample_rows: int = 2,
    max_cell_chars: int = 48,
) -> tuple[str, list[str]]:
    """Extract compact DDL, foreign keys, and representative sample rows from a SQLite file.

    Returns (formatted_schema_prompt, lowercase_table_names).
    """
    path = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT name, sql FROM sqlite_master
            WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL
            ORDER BY name
            """
        )
        tables = cur.fetchall()
        table_names: list[str] = []
        blocks: list[str] = []

        for table_name, create_sql in tables:
            table_names.append(table_name.lower())
            compact_ddl = " ".join(create_sql.strip().split())
            block_lines = [compact_ddl + ";"]

            if sample_rows > 0:
                try:
                    quoted = '"' + table_name.replace('"', '""') + '"'
                    cur.execute(f"SELECT * FROM {quoted} LIMIT {int(sample_rows)}")
                    cols = [desc[0] for desc in (cur.description or [])]
                    rows = cur.fetchall()
                    if rows and cols:
                        block_lines.append(f"-- Sample rows from {table_name} ({', '.join(cols)}):")
                        for row in rows:
                            formatted = ", ".join(_truncate_cell(c, max_cell_chars) for c in row)
                            block_lines.append(f"--   ({formatted})")
                except sqlite3.Error:
                    pass

            blocks.append("\n".join(block_lines))

        return "\n\n".join(blocks), table_names
    finally:
        conn.close()


def build_user_prompt(
    schema_text: str,
    question: str,
    evidence: str = "",
) -> str:
    """Build the standardized user prompt for SFT, DPO, GRPO, and evaluation."""
    parts = [
        "### SQLite Schema",
        schema_text.strip(),
    ]
    if evidence and evidence.strip():
        parts.extend(["", "### Domain Evidence", evidence.strip()])
    parts.extend(
        [
            "",
            "### Question",
            question.strip(),
            "",
            "Respond strictly with <think>...</think> followed by <sql>...</sql>.",
        ]
    )
    return "\n".join(parts)


def build_chat_messages(
    schema_text: str,
    question: str,
    evidence: str = "",
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(schema_text, question, evidence)},
    ]
