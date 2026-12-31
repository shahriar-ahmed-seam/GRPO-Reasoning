"""Curate SFT, off-policy DPO, and zero-variance-filtered GRPO curriculum splits."""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any

import sqlglot
from rich.console import Console
from sqlglot import exp
from tqdm import tqdm

from verisql.config import SandboxConfig
from verisql.prompts import parse_completion
from verisql.verifier.sandbox import (
    GoldSignature,
    SQLiteSandboxPool,
    inspect_sql_ast,
    match_against_gold,
)

console = Console()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def synthesize_structured_cot(row: dict[str, Any]) -> str:
    """Build a deterministic, execution-verified <think>...</think>\\n<sql>...</sql> SFT target."""
    gold_sql = row["gold_sql"].strip()
    ast_info = inspect_sql_ast(gold_sql, allowed_tables=row["allowed_tables"])
    tables_str = ", ".join(ast_info.referenced_tables) if ast_info.referenced_tables else "target table"

    clauses: list[str] = [f"Relevant tables from the schema: {tables_str}."]
    if row.get("evidence"):
        clauses.append(f"Apply domain evidence: {row['evidence'].strip()}.")

    try:
        tree = sqlglot.parse_one(gold_sql, read="sqlite")
        joins = list(tree.find_all(exp.Join))
        if joins:
            clauses.append(f"Join across {len(joins) + 1} table references on their matching keys.")
        if tree.find(exp.Where):
            clauses.append("Apply the required WHERE filtering conditions.")
        if tree.find(exp.Group):
            clauses.append("Aggregate records with GROUP BY to compute summary metrics.")
        if tree.find(exp.Having):
            clauses.append("Filter aggregated groups using HAVING.")
        if tree.args.get("order"):
            clauses.append("Sort the output with ORDER BY to match the requested ranking.")
        if tree.args.get("limit"):
            clauses.append("Restrict the returned rows with LIMIT.")
    except Exception:
        clauses.append("Construct a single read-only SQLite query matching the requested columns and filters.")

    think_body = " ".join(clauses)
    return f"<think>\n{think_body}\n</think>\n<sql>\n{gold_sql}\n</sql>"


def _make_hard_negative_sql(gold_sql: str) -> str | None:
    """Generate a realistic broken/wrong SQL variant as a fallback DPO rejected completion."""
    upper = gold_sql.upper()
    # 1. Flip DESC <-> ASC if ordered
    if " DESC" in upper:
        return re.sub(r"\bDESC\b", "ASC", gold_sql, count=1, flags=re.IGNORECASE)
    if " ASC" in upper:
        return re.sub(r"\bASC\b", "DESC", gold_sql, count=1, flags=re.IGNORECASE)
    # 2. Swap aggregate functions
    if "AVG(" in upper:
        return re.sub(r"\bAVG\(", "SUM(", gold_sql, count=1, flags=re.IGNORECASE)
    if "SUM(" in upper:
        return re.sub(r"\bSUM\(", "COUNT(", gold_sql, count=1, flags=re.IGNORECASE)
    # 3. Drop DISTINCT or HAVING clause
    if "DISTINCT " in upper:
        return re.sub(r"\bDISTINCT\s+", "", gold_sql, count=1, flags=re.IGNORECASE)
    if " HAVING " in upper:
        return re.split(r"\bHAVING\b", gold_sql, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    # 4. Drop WHERE filter
    if " WHERE " in upper:
        before_where = re.split(r"\bWHERE\b", gold_sql, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if before_where:
            return before_where
    # 5. Drop GROUP BY
    if " GROUP BY " in upper:
        return re.split(r"\bGROUP\s+BY\b", gold_sql, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return None


def curate_offline_splits(
    bundle_dir: str | Path,
    min_grpo_complexity: int = 2,
    easy_anchor_ratio: float = 0.15,
    max_grpo_prompts: int = 3500,
    seed: int = 42,
) -> dict[str, int]:
    """Build sft_train.jsonl, bootstrap dpo_train.jsonl, and AST-filtered grpo_train.jsonl offline."""
    root = Path(bundle_dir)
    rng = random.Random(seed)
    master = _read_jsonl(root / "master_train.jsonl")
    if not master:
        raise FileNotFoundError(f"master_train.jsonl not found or empty in {root}")

    rng.shuffle(master)

    # 1. SFT split (all verified examples with structured <think>/<sql> targets)
    sft_rows: list[dict[str, Any]] = []
    for row in tqdm(master, desc="Synthesizing SFT CoT traces"):
        assistant_response = synthesize_structured_cot(row)
        sft_rows.append(
            {
                "id": row["id"],
                "db_id": row["db_id"],
                "difficulty": row["difficulty"],
                "messages": [*row["prompt"], {"role": "assistant", "content": assistant_response}],
            }
        )

    # 2. AST-Filtered Goldilocks GRPO Curriculum (hard/moderate + 15% easy anchor mix) — O(N) partition
    hard_rows: list[dict[str, Any]] = []
    easy_rows: list[dict[str, Any]] = []
    for row in master:
        if row.get("complexity_score", 0) >= min_grpo_complexity or row.get("difficulty") in (
            "moderate",
            "challenging",
        ):
            hard_rows.append(row)
        else:
            easy_rows.append(row)

    n_hard = min(len(hard_rows), int(max_grpo_prompts * (1.0 - easy_anchor_ratio)))
    n_easy = min(len(easy_rows), max_grpo_prompts - n_hard)
    grpo_rows = hard_rows[:n_hard] + easy_rows[:n_easy]
    if not grpo_rows:
        grpo_rows = list(master)
    rng.shuffle(grpo_rows)

    # 3. Bootstrap execution-verified DPO pairs (upgraded when running GPU pass@8 probe)
    dpo_rows: list[dict[str, Any]] = []
    n_workers = min(os.cpu_count() or 4, 8)
    sandbox_pool = SQLiteSandboxPool(
        SandboxConfig(
            max_workers=n_workers,
            max_vm_steps=300_000,
            timeout_seconds=0.5,
        )
    )
    try:
        candidates: list[tuple[dict[str, Any], str]] = []
        for row in master:
            neg_sql = _make_hard_negative_sql(row["gold_sql"])
            if neg_sql and neg_sql.strip().lower() != row["gold_sql"].strip().lower():
                candidates.append((row, neg_sql))

        exec_tasks = [(root / row["db_rel_path"], neg_sql) for row, neg_sql in candidates]
        console.print(f"[cyan]Verifying {len(exec_tasks)} bootstrap DPO negatives across {n_workers} workers...[/cyan]")
        exec_results = sandbox_pool.execute_batch(exec_tasks)

        for (row, neg_sql), res in zip(candidates, exec_results, strict=True):
            gold_sig = GoldSignature.from_dict(row["gold_signature"])
            exact, _ = match_against_gold(res, gold_sig)
            if not exact:
                chosen_text = synthesize_structured_cot(row)
                rejected_text = (
                    "<think>\nLet me query the main table directly without full constraints.\n</think>\n"
                    f"<sql>\n{neg_sql}\n</sql>"
                )
                dpo_rows.append(
                    {
                        "id": row["id"],
                        "db_id": row["db_id"],
                        "difficulty": row["difficulty"],
                        "prompt": row["prompt"],
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": rejected_text}],
                        "rejected_exec_ok": res.ok,
                    }
                )
    finally:
        sandbox_pool.close()

    _write_jsonl(root / "sft_train.jsonl", sft_rows)
    _write_jsonl(root / "grpo_train.jsonl", grpo_rows)
    _write_jsonl(root / "dpo_train.jsonl", dpo_rows)

    summary = {
        "sft_train": len(sft_rows),
        "grpo_train": len(grpo_rows),
        "dpo_train": len(dpo_rows),
    }
    console.print(f"[green]Curated offline splits:[/green] {summary}")
    return summary


def run_pass_at_k_probe(
    bundle_dir: str | Path,
    model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
    num_samples: int = 8,
    max_prompts: int = 5000,
    temperature: float = 0.8,
    max_tokens: int = 512,
    gpu_memory_utilization: float = 0.85,
) -> dict[str, int]:
    """Run batched vLLM pass@k rollouts on GPU to mine true on-policy DPO pairs & Goldilocks GRPO prompts.

    - Keeps prompts with 0 < pass_rate < 1 (plus hard 0/k shaped prompts) in grpo_train.jsonl
    - Emits real base-model (chosen_exec_pass, rejected_exec_fail) pairs into dpo_train.jsonl
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    root = Path(bundle_dir)
    master = _read_jsonl(root / "master_train.jsonl")[:max_prompts]
    if not master:
        raise FileNotFoundError(f"master_train.jsonl not found in {root}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    formatted_prompts = [
        tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        for row in master
    ]

    llm = LLM(
        model=model_name,
        dtype="half",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=2048,
    )
    sampling_params = SamplingParams(
        n=num_samples,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
    )

    console.print(f"[cyan]Running vLLM pass@{num_samples} probe on {len(master)} prompts...[/cyan]")
    outputs = llm.generate(formatted_prompts, sampling_params)

    pool = SQLiteSandboxPool(SandboxConfig(max_workers=4))
    grpo_goldilocks: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    stats = {"all_pass_dropped": 0, "goldilocks_kept": 0, "zero_pass_kept": 0, "dpo_pairs": 0}

    try:
        for row, req_out in zip(master, outputs, strict=True):
            completions = [o.text for o in req_out.outputs]
            parsed = [parse_completion(c) for c in completions]
            tasks = [(root / row["db_rel_path"], p.sql) for p in parsed]
            exec_res_list = pool.execute_batch(tasks)
            gold_sig = GoldSignature.from_dict(row["gold_signature"])

            passing: list[str] = []
            failing: list[str] = []
            for comp_text, p, res in zip(completions, parsed, exec_res_list, strict=True):
                exact, _ = match_against_gold(res, gold_sig)
                if p.strict_format_ok and exact:
                    passing.append(comp_text)
                else:
                    failing.append(comp_text)

            pass_rate = len(passing) / max(len(completions), 1)
            row_with_probe = {**row, "base_pass_rate": round(pass_rate, 3)}

            if len(passing) == len(completions):
                stats["all_pass_dropped"] += 1
            elif passing and failing:
                stats["goldilocks_kept"] += 1
                grpo_goldilocks.append(row_with_probe)
                dpo_pairs.append(
                    {
                        "id": row["id"],
                        "db_id": row["db_id"],
                        "difficulty": row["difficulty"],
                        "prompt": row["prompt"],
                        "chosen": [{"role": "assistant", "content": passing[0]}],
                        "rejected": [{"role": "assistant", "content": failing[0]}],
                        "base_pass_rate": round(pass_rate, 3),
                    }
                )
                stats["dpo_pairs"] += 1
            else:
                # 0/k prompts still provide dense AST/signature gradient under shaped Dr.GRPO
                if row.get("complexity_score", 0) >= 2:
                    stats["zero_pass_kept"] += 1
                    grpo_goldilocks.append(row_with_probe)
                    dpo_pairs.append(
                        {
                            "id": row["id"],
                            "db_id": row["db_id"],
                            "difficulty": row["difficulty"],
                            "prompt": row["prompt"],
                            "chosen": [{"role": "assistant", "content": synthesize_structured_cot(row)}],
                            "rejected": [{"role": "assistant", "content": failing[0]}],
                            "base_pass_rate": 0.0,
                        }
                    )
                    stats["dpo_pairs"] += 1
    finally:
        pool.close()

    _write_jsonl(root / "grpo_train.jsonl", grpo_goldilocks)
    _write_jsonl(root / "dpo_train.jsonl", dpo_pairs)
    console.print(f"[green]Pass@{num_samples} probe complete:[/green] {stats}")
    return stats
