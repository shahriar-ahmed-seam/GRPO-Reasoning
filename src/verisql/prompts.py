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

DIRECT_SQL_SYSTEM_PROMPT = """You are an expert SQLite Text-to-SQL engine.
Given a SQLite database schema, sample rows, optional domain evidence, and a natural language question, output ONLY a single valid, read-only SQLite SELECT (or WITH ... SELECT) query inside ```sql ... ``` fences, with no extra explanation."""

_FULL_RESPONSE_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<sql>(?P<sql>.*?)</sql>\s*$",
    re.DOTALL,
)
_LOOSE_SQL_RE = re.compile(r"<sql>(?P<sql>.*?)</sql>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_SQL_RE = re.compile(r"<sql>(?P<sql>[\s\S]+)$", re.IGNORECASE)
_FENCE_SQL_RE = re.compile(r"```(?:sql)?\s*(?P<sql>.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_FENCE_SQL_RE = re.compile(r"```sql\s*(?P<sql>[\s\S]+)$", re.IGNORECASE)
_LENIENT_SQL_STMT_RE = re.compile(
    r"(?:^|[\n\r>])\s*(?P<sql>(?:WITH\s+[A-Za-z_\"`\[]\S*\s+AS\s*\(|SELECT\b)[\s\S]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedCompletion:
    strict_format_ok: bool
    think_text: str
    sql: str
    has_trailing_or_extra_text: bool
    extraction_mode: str = "strict_xml"


def parse_completion(text: str) -> ParsedCompletion:
    """Strictly validate <think>...</think>\\n<sql>...</sql> and extract SQL with lenient fallbacks."""
    raw = (text or "").strip()
    if not raw:
        return ParsedCompletion(
            strict_format_ok=False,
            think_text="",
            sql="",
            has_trailing_or_extra_text=False,
            extraction_mode="empty",
        )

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
            extraction_mode="strict_xml" if valid else "loose_xml",
        )

    # Fallback 1: Last explicit <sql>...</sql> block
    loose_matches = list(_LOOSE_SQL_RE.finditer(raw))
    if loose_matches:
        sql_cand = _clean_sql_block(loose_matches[-1].group("sql"))
        if sql_cand:
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=sql_cand,
                has_trailing_or_extra_text=True,
                extraction_mode="loose_xml",
            )

    # Fallback 2: Unclosed <sql>... tag (truncated completion)
    unclosed_xml = _UNCLOSED_SQL_RE.search(raw)
    if unclosed_xml:
        sql_cand = _clean_sql_block(unclosed_xml.group("sql"))
        if sql_cand:
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=sql_cand,
                has_trailing_or_extra_text=True,
                extraction_mode="unclosed_xml",
            )

    # Fallback 3: Last markdown fenced SQL block
    fence_matches = list(_FENCE_SQL_RE.finditer(raw))
    for fm in reversed(fence_matches):
        sql_cand = _clean_sql_block(fm.group("sql"))
        if sql_cand.upper().startswith(("SELECT", "WITH")):
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=sql_cand,
                has_trailing_or_extra_text=True,
                extraction_mode="markdown_fence",
            )
    if fence_matches:
        sql_cand = _clean_sql_block(fence_matches[-1].group("sql"))
        if sql_cand:
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=sql_cand,
                has_trailing_or_extra_text=True,
                extraction_mode="markdown_fence",
            )

    unclosed_fence = _UNCLOSED_FENCE_SQL_RE.search(raw)
    if unclosed_fence:
        sql_cand = _clean_sql_block(unclosed_fence.group("sql"))
        if sql_cand:
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=sql_cand,
                has_trailing_or_extra_text=True,
                extraction_mode="unclosed_fence",
            )

    # Fallback 4: Direct SELECT / WITH or post-</think> lenient statement recovery
    post_think = raw.split("</think>")[-1] if "</think>" in raw.lower() else raw
    post_think = re.sub(r"</?(?:think|sql)>", "\n", post_think, flags=re.IGNORECASE).strip()
    if post_think.upper().startswith(("SELECT", "WITH")):
        stmt = post_think.split(";")[0].strip()
        return ParsedCompletion(
            strict_format_ok=False,
            think_text="",
            sql=_clean_sql_block(stmt),
            has_trailing_or_extra_text=True,
            extraction_mode="lenient_regex",
        )

    stmt_matches = list(_LENIENT_SQL_STMT_RE.finditer(post_think))
    if stmt_matches:
        stmt = stmt_matches[-1].group("sql").split(";")[0].strip()
        stmt = re.split(r"\n\s*\n", stmt)[0].strip()
        cleaned = _clean_sql_block(stmt)
        if cleaned.upper().startswith(("SELECT", "WITH")):
            return ParsedCompletion(
                strict_format_ok=False,
                think_text="",
                sql=cleaned,
                has_trailing_or_extra_text=True,
                extraction_mode="lenient_regex",
            )

    return ParsedCompletion(
        strict_format_ok=False,
        think_text="",
        sql="",
        has_trailing_or_extra_text=True,
        extraction_mode="empty",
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
    prompt_style: str = "think_xml",
) -> str:
    """Build the standardized user prompt for SFT, DPO, GRPO, and evaluation."""
    parts = [
        "### SQLite Schema",
        schema_text.strip(),
    ]
    if evidence and evidence.strip():
        parts.extend(["", "### Domain Evidence", evidence.strip()])
    closing = (
        "Output ONLY the SQLite query inside ```sql ... ``` fences."
        if prompt_style == "direct_sql"
        else "Respond strictly with <think>...</think> followed by <sql>...</sql>."
    )
    parts.extend(
        [
            "",
            "### Question",
            question.strip(),
            "",
            closing,
        ]
    )
    return "\n".join(parts)


def build_chat_messages(
    schema_text: str,
    question: str,
    evidence: str = "",
    prompt_style: str = "think_xml",
) -> list[dict[str, str]]:
    sys_prompt = DIRECT_SQL_SYSTEM_PROMPT if prompt_style == "direct_sql" else SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": build_user_prompt(schema_text, question, evidence, prompt_style=prompt_style)},
    ]


def extract_schema_from_messages(messages: list[dict[str, str]]) -> str:
    """Recover serialized SQLite schema text from an existing prompt message list."""
    user_msg = next((m["content"] for m in messages if m.get("role") == "user"), "")
    if "### SQLite Schema\n" in user_msg:
        body = user_msg.split("### SQLite Schema\n", 1)[1]
    else:
        body = user_msg
    for marker in ("\n\n### Domain Evidence", "\n\n### Question"):
        if marker in body:
            return body.split(marker, 1)[0].strip()
    return body.strip()
