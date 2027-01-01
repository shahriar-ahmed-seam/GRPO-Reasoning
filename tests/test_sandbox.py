"""Tests for the read-only SQLite VM-opcode sandbox, AST grounding, and result equivalence."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from verisql.config import SandboxConfig
from verisql.verifier.sandbox import (
    build_gold_signature,
    execute_sql_safe,
    inspect_sql_ast,
    match_against_gold,
    match_against_gold_bird_set,
)


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_corp.sqlite"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT);
        CREATE TABLE employees (emp_id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary REAL);
        INSERT INTO departments VALUES (1, 'Eng'), (2, 'Research');
        INSERT INTO employees VALUES
            (1, 'Alice', 1, 120000.0),
            (2, 'Bob', 1, 130000.0),
            (3, 'Cara', 2, 150000.0);
        """
    )
    conn.commit()
    conn.close()
    return db_file


def test_ast_blocks_ddl_dml_and_multi_statement() -> None:
    allowed = ["departments", "employees"]
    assert not inspect_sql_ast("DROP TABLE employees", allowed).is_read_only
    assert not inspect_sql_ast("DELETE FROM employees WHERE emp_id = 1", allowed).is_read_only
    assert not inspect_sql_ast("SELECT * FROM employees; DROP TABLE employees;", allowed).is_valid_sql


def test_ast_handles_cte_aliases_and_count_star() -> None:
    allowed = ["departments", "employees"]
    sql = """
    WITH eng_emps AS (
        SELECT e.emp_id, e.salary FROM employees e JOIN departments d ON e.dept_id = d.dept_id
    )
    SELECT COUNT(*) FROM eng_emps
    """
    info = inspect_sql_ast(sql, allowed)
    assert info.is_valid_sql
    assert info.is_read_only
    assert info.schema_grounded
    assert info.all_tables_exist
    assert info.referenced_tables == ("departments", "employees")
    assert not info.uses_select_star  # COUNT(*) must not trigger SELECT * flag
    assert info.complexity_score >= 4


def test_ast_rejects_select_1_as_ungrounded() -> None:
    info = inspect_sql_ast("SELECT 1", ["departments", "employees"])
    assert info.is_valid_sql
    assert info.is_read_only
    assert not info.schema_grounded
    assert not info.all_tables_exist


def test_sandbox_kills_infinite_recursive_cte(sample_db: Path) -> None:
    runaway_sql = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM cnt
    )
    SELECT COUNT(*) FROM cnt
    """
    res = execute_sql_safe(
        sample_db,
        runaway_sql,
        max_vm_steps=50_000,
        timeout_seconds=1.0,
        progress_handler_interval=5_000,
    )
    assert not res.ok
    assert res.timed_out
    assert res.elapsed_ms < 1500


def test_order_sensitive_vs_unordered_and_float_tolerance(sample_db: Path) -> None:
    cfg = SandboxConfig(max_workers=1, float_tol=1e-4)

    # Unordered query: reversed row order must still match
    gold_unordered, _ = build_gold_signature(sample_db, "SELECT dept_name FROM departments", cfg)
    assert gold_unordered is not None and not gold_unordered.order_sensitive
    rev_res = execute_sql_safe(sample_db, "SELECT dept_name FROM departments ORDER BY dept_name DESC")
    exact, jaccard = match_against_gold(rev_res, gold_unordered)
    assert exact and jaccard == 1.0

    # Ordered query: reversed order must NOT match
    gold_ordered, _ = build_gold_signature(
        sample_db, "SELECT name, salary FROM employees ORDER BY salary DESC", cfg
    )
    assert gold_ordered is not None and gold_ordered.order_sensitive
    wrong_order = execute_sql_safe(sample_db, "SELECT name, salary FROM employees ORDER BY salary ASC")
    exact_ord, jaccard_ord = match_against_gold(wrong_order, gold_ordered)
    assert not exact_ord
    assert jaccard_ord > 0.5  # Same values, wrong order -> partial Jaccard credit

    # Float equivalence: 125000.00001 matches 125000
    gold_avg, _ = build_gold_signature(
        sample_db, "SELECT AVG(salary) FROM employees WHERE dept_id = 1", cfg
    )
    assert gold_avg is not None
    approx_res = execute_sql_safe(sample_db, "SELECT 125000.00001 FROM employees LIMIT 1")
    exact_f, _ = match_against_gold(approx_res, gold_avg, float_tol=1e-4)
    assert exact_f


def test_bird_set_vs_multiset_equivalence(sample_db: Path) -> None:
    cfg = SandboxConfig(max_workers=1, float_tol=1e-4)
    # Gold uses DISTINCT (2 unique dept_ids: 1, 2)
    gold_distinct, _ = build_gold_signature(sample_db, "SELECT DISTINCT dept_id FROM employees", cfg)
    assert gold_distinct is not None and gold_distinct.set_hash

    # Candidate omits DISTINCT (returns 1, 1, 2 -> 3 rows)
    dup_res = execute_sql_safe(sample_db, "SELECT dept_id FROM employees")
    strict_exact, _ = match_against_gold(dup_res, gold_distinct)
    bird_set_exact = match_against_gold_bird_set(dup_res, gold_distinct.set_hash)

    assert not strict_exact  # Strict multiset rejects 3 rows vs 2 rows
    assert bird_set_exact  # Official BIRD set(res) == set(gold) accepts identical unique row set
