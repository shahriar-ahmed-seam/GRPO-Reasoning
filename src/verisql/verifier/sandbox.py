"""Thread- and process-safe read-only SQLite execution sandbox with VM-opcode caps."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from verisql.config import SandboxConfig

_ALLOWED_ROOT_EXPRS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_FORBIDDEN_KEYWORDS = (
    "INSERT ",
    "UPDATE ",
    "DELETE ",
    "DROP ",
    "ALTER ",
    "CREATE ",
    "ATTACH ",
    "DETACH ",
    "PRAGMA ",
    "REPLACE ",
    "VACUUM",
    "REINDEX",
)


@dataclass(frozen=True)
class ASTInspection:
    is_valid_sql: bool
    is_read_only: bool
    referenced_tables: tuple[str, ...]
    schema_grounded: bool
    all_tables_exist: bool
    has_top_level_order_by: bool
    uses_select_star: bool
    complexity_score: int
    error: str = ""


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    rows: tuple[tuple[Any, ...], ...]
    col_count: int
    row_count: int
    vm_steps: int
    elapsed_ms: float
    timed_out: bool
    truncated: bool = False
    error: str = ""


@dataclass(frozen=True)
class GoldSignature:
    order_sensitive: bool
    col_count: int
    row_count: int
    result_hash: str
    unordered_hash: str
    gold_vm_steps: int
    gold_uses_star: bool
    sample_value_tokens: tuple[str, ...]
    set_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sample_value_tokens"] = list(self.sample_value_tokens)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldSignature:
        return cls(
            order_sensitive=bool(data["order_sensitive"]),
            col_count=int(data["col_count"]),
            row_count=int(data["row_count"]),
            result_hash=str(data["result_hash"]),
            unordered_hash=str(data["unordered_hash"]),
            gold_vm_steps=int(data.get("gold_vm_steps", 0)),
            gold_uses_star=bool(data.get("gold_uses_star", False)),
            sample_value_tokens=tuple(data.get("sample_value_tokens", ())),
            set_hash=str(data.get("set_hash", "")),
        )


def inspect_sql_ast(sql: str, allowed_tables: Iterable[str] | None = None) -> ASTInspection:
    """Parse SQLite SQL with sqlglot, enforce read-only single statement, and verify schema grounding."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        return ASTInspection(
            is_valid_sql=False,
            is_read_only=False,
            referenced_tables=(),
            schema_grounded=False,
            all_tables_exist=False,
            has_top_level_order_by=False,
            uses_select_star=False,
            complexity_score=0,
            error="Empty SQL",
        )

    upper = cleaned.upper()
    if any(kw in upper for kw in _FORBIDDEN_KEYWORDS):
        # Double-check via AST before rejecting (in case a string literal contains 'UPDATE ')
        pass

    try:
        expressions = sqlglot.parse(cleaned, read="sqlite")
    except Exception as exc:
        return ASTInspection(
            is_valid_sql=False,
            is_read_only=False,
            referenced_tables=(),
            schema_grounded=False,
            all_tables_exist=False,
            has_top_level_order_by=False,
            uses_select_star=False,
            complexity_score=0,
            error=f"ParseError: {exc}",
        )

    expressions = [e for e in expressions if e is not None]
    if len(expressions) != 1:
        return ASTInspection(
            is_valid_sql=False,
            is_read_only=False,
            referenced_tables=(),
            schema_grounded=False,
            all_tables_exist=False,
            has_top_level_order_by=False,
            uses_select_star=False,
            complexity_score=0,
            error=f"Expected single SQL statement, got {len(expressions)}",
        )

    root = expressions[0]
    if not isinstance(root, _ALLOWED_ROOT_EXPRS):
        return ASTInspection(
            is_valid_sql=True,
            is_read_only=False,
            referenced_tables=(),
            schema_grounded=False,
            all_tables_exist=False,
            has_top_level_order_by=False,
            uses_select_star=False,
            complexity_score=0,
            error=f"Forbidden statement type: {type(root).__name__}",
        )

    # Collect CTE alias names so they are not flagged as hallucinated tables
    cte_names = {
        cte.alias_or_name.lower()
        for cte in root.find_all(exp.CTE)
        if cte.alias_or_name
    }
    referenced = sorted(
        {
            tbl.name.lower()
            for tbl in root.find_all(exp.Table)
            if tbl.name and tbl.name.lower() not in cte_names
        }
    )

    allowed_set = {t.lower() for t in allowed_tables} if allowed_tables is not None else None
    if allowed_set is not None:
        all_exist = bool(referenced) and all(t in allowed_set for t in referenced)
        schema_grounded = bool(referenced) and any(t in allowed_set for t in referenced)
    else:
        all_exist = bool(referenced)
        schema_grounded = bool(referenced)

    has_order = root.args.get("order") is not None
    # Detect explicit SELECT * (excluding COUNT(*))
    uses_star = False
    for star in root.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            uses_star = True
            break

    complexity = (
        len(list(root.find_all(exp.Join))) * 2
        + len(list(root.find_all(exp.Group)))
        + len(list(root.find_all(exp.Having)))
        + len(list(root.find_all(exp.Subquery))) * 2
        + len(list(root.find_all(exp.CTE))) * 2
        + len(list(root.find_all(exp.Window))) * 2
        + len(list(root.find_all(exp.Case)))
        + len(list(root.find_all(exp.Union))) * 2
        + len(list(root.find_all(exp.Intersect))) * 2
        + len(list(root.find_all(exp.Except))) * 2
    )

    return ASTInspection(
        is_valid_sql=True,
        is_read_only=True,
        referenced_tables=tuple(referenced),
        schema_grounded=schema_grounded,
        all_tables_exist=all_exist,
        has_top_level_order_by=has_order,
        uses_select_star=uses_star,
        complexity_score=complexity,
    )


def _canonicalize_cell(val: Any, float_tol: float = 1e-4) -> list[Any]:
    if val is None:
        return ["N", None]
    if isinstance(val, bool):
        return ["I", int(val)]
    if isinstance(val, int):
        return ["F", float(val)]
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ["S", str(val)]
        decimals = max(0, int(round(-math.log10(float_tol))))
        rounded = round(val, decimals)
        if rounded == -0.0:
            rounded = 0.0
        return ["F", rounded]
    if isinstance(val, bytes):
        return ["B", val.hex()]
    text = str(val).strip()
    # Attempt numeric normalization for numeric strings like "12.00" vs 12
    try:
        num = float(text)
        if not (math.isnan(num) or math.isinf(num)):
            decimals = max(0, int(round(-math.log10(float_tol))))
            rounded = round(num, decimals)
            if rounded == -0.0:
                rounded = 0.0
            return ["F", rounded]
    except ValueError:
        pass
    return ["S", text]


def _canonicalize_rows(
    rows: Iterable[tuple[Any, ...]],
    float_tol: float = 1e-4,
) -> list[list[list[Any]]]:
    return [[_canonicalize_cell(cell, float_tol=float_tol) for cell in row] for row in rows]


def _hash_canonical_rows(canonical_rows: list[list[list[Any]]], ordered: bool) -> str:
    payload = canonical_rows if ordered else sorted(canonical_rows, key=lambda r: json.dumps(r, sort_keys=True))
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hash_canonical_row_set(canonical_rows: list[list[list[Any]]]) -> str:
    """Duplicate-collapsed set hash matching official BIRD evaluation.py set(res) == set(gold)."""
    unique_rows = sorted({json.dumps(r, separators=(",", ":"), sort_keys=True) for r in canonical_rows})
    encoded = json.dumps(unique_rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_execution_set_hash(exec_res: ExecutionResult, float_tol: float = 1e-4) -> str:
    """Compute official BIRD duplicate-collapsed canonical set hash for a successful ExecutionResult."""
    if not exec_res.ok:
        return ""
    canonical = _canonicalize_rows(exec_res.rows, float_tol=float_tol)
    return _hash_canonical_row_set(canonical)


def compute_execution_multiset_hash(
    exec_res: ExecutionResult,
    ordered: bool = False,
    float_tol: float = 1e-4,
) -> str:
    """Compute canonical multiset (or ordered list) hash for majority voting."""
    if not exec_res.ok:
        return ""
    canonical = _canonicalize_rows(exec_res.rows, float_tol=float_tol)
    return f"{exec_res.col_count}:{exec_res.row_count}:{_hash_canonical_rows(canonical, ordered=ordered)}"


def _extract_sample_tokens(canonical_rows: list[list[list[Any]]], max_tokens: int = 64) -> tuple[str, ...]:
    tokens: list[str] = []
    seen: set[str] = set()
    for row in canonical_rows[:50]:
        for cell in row:
            tok = f"{cell[0]}:{cell[1]}"
            if tok not in seen:
                seen.add(tok)
                tokens.append(tok)
                if len(tokens) >= max_tokens:
                    return tuple(tokens)
    return tuple(tokens)


def execute_sql_safe(
    db_path: str | Path,
    sql: str,
    max_vm_steps: int = 2_000_000,
    timeout_seconds: float = 1.5,
    progress_handler_interval: int = 10_000,
    max_rows: int = 5_000,
) -> ExecutionResult:
    """Execute a SQLite query read-only with deterministic VM-opcode and wall-clock guards."""
    path = Path(db_path).resolve()
    if not path.exists():
        return ExecutionResult(
            ok=False,
            rows=(),
            col_count=0,
            row_count=0,
            vm_steps=0,
            elapsed_ms=0.0,
            timed_out=False,
            error=f"Database not found: {path}",
        )

    vm_steps = 0
    timed_out = False
    start = time.monotonic()

    def _progress_handler() -> int:
        nonlocal vm_steps, timed_out
        vm_steps += progress_handler_interval
        if vm_steps >= max_vm_steps or (time.monotonic() - start) >= timeout_seconds:
            timed_out = True
            return 1  # Non-zero aborts SQLite VM cleanly
        return 0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(
            f"file:{path}?mode=ro&immutable=1",
            uri=True,
            timeout=timeout_seconds,
            check_same_thread=False,
        )
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.set_progress_handler(_progress_handler, progress_handler_interval)

        cur = conn.cursor()
        cur.execute(sql)
        col_count = len(cur.description) if cur.description else 0
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]
        elapsed_ms = (time.monotonic() - start) * 1000.0
        return ExecutionResult(
            ok=True,
            rows=tuple(tuple(r) for r in fetched),
            col_count=col_count,
            row_count=len(fetched),
            vm_steps=vm_steps,
            elapsed_ms=elapsed_ms,
            timed_out=False,
            truncated=truncated,
        )
    except sqlite3.OperationalError as exc:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        is_interrupt = timed_out or "interrupted" in str(exc).lower()
        return ExecutionResult(
            ok=False,
            rows=(),
            col_count=0,
            row_count=0,
            vm_steps=vm_steps,
            elapsed_ms=elapsed_ms,
            timed_out=is_interrupt,
            error="Timeout/VMOpcodeLimit" if is_interrupt else str(exc),
        )
    except sqlite3.Error as exc:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        return ExecutionResult(
            ok=False,
            rows=(),
            col_count=0,
            row_count=0,
            vm_steps=vm_steps,
            elapsed_ms=elapsed_ms,
            timed_out=timed_out,
            error=str(exc),
        )
    finally:
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
                conn.close()
            except sqlite3.Error:
                pass


def build_gold_signature(
    db_path: str | Path,
    gold_sql: str,
    sandbox_cfg: SandboxConfig | None = None,
) -> tuple[GoldSignature | None, ExecutionResult]:
    """Pre-execute a gold SQL query once and compute its cached canonical signature."""
    cfg = sandbox_cfg or SandboxConfig()
    ast_info = inspect_sql_ast(gold_sql)
    exec_res = execute_sql_safe(
        db_path=db_path,
        sql=gold_sql,
        max_vm_steps=cfg.max_vm_steps * 2,  # Slight headroom for gold precomputation
        timeout_seconds=max(cfg.timeout_seconds * 2.0, 3.0),
        progress_handler_interval=cfg.progress_handler_interval,
    )
    if not exec_res.ok:
        return None, exec_res

    canonical = _canonicalize_rows(exec_res.rows, float_tol=cfg.float_tol)
    ordered_hash = _hash_canonical_rows(canonical, ordered=True)
    unordered_hash = _hash_canonical_rows(canonical, ordered=False)
    set_hash = _hash_canonical_row_set(canonical)
    sig = GoldSignature(
        order_sensitive=ast_info.has_top_level_order_by,
        col_count=exec_res.col_count,
        row_count=exec_res.row_count,
        result_hash=ordered_hash if ast_info.has_top_level_order_by else unordered_hash,
        unordered_hash=unordered_hash,
        gold_vm_steps=exec_res.vm_steps,
        gold_uses_star=ast_info.uses_select_star,
        sample_value_tokens=_extract_sample_tokens(canonical),
        set_hash=set_hash,
    )
    return sig, exec_res


def match_against_gold_bird_set(
    exec_res: ExecutionResult,
    gold_set_hash: str,
    float_tol: float = 1e-4,
) -> bool:
    """Official BIRD evaluation.py set-based equivalence (set(pred_rows) == set(gold_rows))."""
    if not exec_res.ok or not gold_set_hash:
        return False
    return compute_execution_set_hash(exec_res, float_tol=float_tol) == gold_set_hash


def match_against_gold(
    exec_res: ExecutionResult,
    gold: GoldSignature,
    float_tol: float = 1e-4,
) -> tuple[bool, float]:
    """Compare an execution result against a precomputed GoldSignature.

    Returns (exact_match, token_jaccard_similarity).
    """
    if not exec_res.ok:
        return False, 0.0

    canonical = _canonicalize_rows(exec_res.rows, float_tol=float_tol)
    cand_hash = _hash_canonical_rows(canonical, ordered=gold.order_sensitive)
    exact = (
        exec_res.col_count == gold.col_count
        and exec_res.row_count == gold.row_count
        and cand_hash == gold.result_hash
    )
    if exact:
        return True, 1.0

    # Partial value-token Jaccard overlap for smooth dense RL signal on near-misses
    cand_tokens = set(_extract_sample_tokens(canonical))
    gold_tokens = set(gold.sample_value_tokens)
    if not cand_tokens and not gold_tokens:
        jaccard = 1.0 if (exec_res.row_count == 0 and gold.row_count == 0) else 0.0
    elif not cand_tokens or not gold_tokens:
        jaccard = 0.0
    else:
        jaccard = len(cand_tokens & gold_tokens) / len(cand_tokens | gold_tokens)
    return False, jaccard


def _pool_worker(task: tuple[str, str, int, float, int]) -> ExecutionResult:
    db_path, sql, max_vm_steps, timeout_seconds, interval = task
    return execute_sql_safe(
        db_path=db_path,
        sql=sql,
        max_vm_steps=max_vm_steps,
        timeout_seconds=timeout_seconds,
        progress_handler_interval=interval,
    )


class SQLiteSandboxPool:
    """Reusable CUDA/vLLM-safe thread pool for parallel read-only SQLite verification.

    Uses independent immutable read-only sqlite3 connections per task (C engine releases the GIL)
    instead of forked processes, preventing POSIX fork deadlocks in multithreaded PyTorch/vLLM runtimes.
    """

    def __init__(self, cfg: SandboxConfig | None = None) -> None:
        self.cfg = cfg or SandboxConfig()
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.cfg.max_workers)
        return self._executor

    def execute_batch(self, items: list[tuple[str | Path, str]]) -> list[ExecutionResult]:
        if not items:
            return []
        tasks = [
            (
                str(db_path),
                sql,
                self.cfg.max_vm_steps,
                self.cfg.timeout_seconds,
                self.cfg.progress_handler_interval,
            )
            for db_path, sql in items
        ]
        if self.cfg.max_workers <= 1 or len(tasks) == 1:
            return [_pool_worker(t) for t in tasks]
        executor = self._get_executor()
        return list(executor.map(_pool_worker, tasks))

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> SQLiteSandboxPool:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
