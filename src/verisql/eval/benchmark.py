"""Multi-backend held-out evaluation harness (Spider-Dev & BIRD Mini-Dev EX@k)."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import httpx
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from verisql.config import SandboxConfig
from verisql.prompts import parse_completion
from verisql.verifier.sandbox import GoldSignature, SQLiteSandboxPool, match_against_gold

console = Console()
BackendType = Literal["vllm", "ollama", "openai", "gold"]


def unbiased_pass_at_k(n: int, c: int, m: int) -> float:
    """Exact unbiased Chen et al. (Codex) pass@m estimator from n samples with c successes."""
    if n - c < m:
        return 1.0
    return 1.0 - (math.comb(n - c, m) / math.comb(n, m))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _generate_vllm(
    records: list[dict[str, Any]],
    model_name: str,
    adapter_path: str | None,
    k: int,
    temperature: float,
    max_tokens: int,
    quantization: str | None = None,
) -> tuple[list[list[str]], list[float]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_model_len = 4096
    max_prompt_toks = max_model_len - max_tokens - 64
    prompts: list[str] = []
    for r in records:
        ptxt = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        tok_ids = tokenizer.encode(ptxt, add_special_tokens=False)
        if len(tok_ids) > max_prompt_toks:
            # Keep system/header + end (Question + instructions) if a massive schema overflows
            head = tok_ids[: max_prompt_toks - 512]
            tail = tok_ids[-512:]
            ptxt = tokenizer.decode(head + tail, skip_special_tokens=False)
        prompts.append(ptxt)

    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "dtype": "half",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.85,
        "enable_lora": bool(adapter_path),
    }
    if adapter_path:
        llm_kwargs["max_lora_rank"] = 64
    if quantization:
        llm_kwargs["quantization"] = quantization
        if quantization == "bitsandbytes":
            llm_kwargs["load_format"] = "bitsandbytes"

    llm = LLM(**llm_kwargs)
    params = SamplingParams(
        n=k,
        temperature=0.0 if k == 1 else temperature,
        top_p=1.0 if k == 1 else 0.95,
        max_tokens=max_tokens,
    )
    lora_req = LoRARequest("verisql_adapter", 1, adapter_path) if adapter_path else None

    t0 = time.monotonic()
    outputs = llm.generate(prompts, params, lora_request=lora_req)
    total_ms = (time.monotonic() - t0) * 1000.0
    avg_ms = total_ms / max(len(records), 1)
    completions = [[cand.text for cand in req_out.outputs] for req_out in outputs]
    latencies = [avg_ms] * len(records)
    return completions, latencies


def _generate_ollama(
    records: list[dict[str, Any]],
    model_name: str,
    k: int,
    temperature: float,
    max_tokens: int,
) -> tuple[list[list[str]], list[float]]:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    all_comps: list[list[str]] = []
    latencies: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        for row in tqdm(records, desc=f"Ollama eval ({model_name})"):
            row_comps: list[str] = []
            t0 = time.monotonic()
            for _ in range(k):
                resp = client.post(
                    f"{host}/api/chat",
                    json={
                        "model": model_name,
                        "messages": row["prompt"],
                        "stream": False,
                        "options": {
                            "temperature": 0.0 if k == 1 else temperature,
                            "num_predict": max_tokens,
                        },
                    },
                )
                resp.raise_for_status()
                row_comps.append(resp.json()["message"]["content"])
            latencies.append((time.monotonic() - t0) * 1000.0 / k)
            all_comps.append(row_comps)
    return all_comps, latencies


def _generate_openai_api(
    records: list[dict[str, Any]],
    model_name: str,
    k: int,
    temperature: float,
    max_tokens: int,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[list[list[str]], list[float]]:
    endpoint = (base_url or os.environ.get("RIVAL_API_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
    key = api_key or os.environ.get("RIVAL_API_KEY", "")
    if not key:
        raise ValueError("RIVAL_API_KEY (or --api-key) is required for OpenAI-compatible API eval.")

    all_comps: list[list[str]] = []
    latencies: list[float] = []
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    with httpx.Client(timeout=90.0, headers=headers) as client:
        for row in tqdm(records, desc=f"API eval ({model_name})"):
            t0 = time.monotonic()
            row_comps: list[str] = []
            for _ in range(k):
                resp = client.post(
                    f"{endpoint}/chat/completions",
                    json={
                        "model": model_name,
                        "messages": row["prompt"],
                        "temperature": 0.0 if k == 1 else temperature,
                        "max_tokens": max_tokens,
                    },
                )
                resp.raise_for_status()
                row_comps.append(resp.json()["choices"][0]["message"]["content"])
            latencies.append((time.monotonic() - t0) * 1000.0 / k)
            all_comps.append(row_comps)
    return all_comps, latencies


def evaluate_split(
    split_path: str | Path,
    bundle_dir: str | Path,
    backend: BackendType,
    model_name: str,
    label: str | None = None,
    adapter_path: str | None = None,
    k: int = 1,
    temperature: float = 0.7,
    max_tokens: int = 512,
    limit: int | None = None,
    quantization: str | None = None,
    output_path: str | Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run execution-verified evaluation on Spider-Dev, BIRD Mini-Dev, or a custom JSONL split."""
    split_file = Path(split_path)
    root = Path(bundle_dir)
    records = _load_jsonl(split_file)
    if limit is not None and limit > 0:
        records = records[:limit]
    if not records:
        raise ValueError(f"No evaluation records found in {split_file}")

    if backend == "gold":
        completions_per_row = [[f"<think>\nGold reference SQL.\n</think>\n<sql>\n{r['gold_sql']}\n</sql>"] * k for r in records]
        latencies = [0.1] * len(records)
    elif backend == "vllm":
        completions_per_row, latencies = _generate_vllm(
            records, model_name, adapter_path, k, temperature, max_tokens, quantization=quantization
        )
    elif backend == "ollama":
        completions_per_row, latencies = _generate_ollama(records, model_name, k, temperature, max_tokens)
    elif backend == "openai":
        completions_per_row, latencies = _generate_openai_api(
            records, model_name, k, temperature, max_tokens, base_url=base_url, api_key=api_key
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    sandbox_cfg = SandboxConfig(
        max_workers=1 if len(records) <= 20 else 4,
        max_vm_steps=20_000_000,
        timeout_seconds=10.0,
    )
    pool = SQLiteSandboxPool(sandbox_cfg)

    flat_tasks: list[tuple[Path, str]] = []
    flat_meta: list[tuple[int, int, Any]] = []
    for row_idx, (row, comps) in enumerate(zip(records, completions_per_row, strict=True)):
        for cand_idx, comp in enumerate(comps):
            parsed = parse_completion(comp)
            flat_tasks.append((root / row["db_rel_path"], parsed.sql))
            flat_meta.append((row_idx, cand_idx, parsed))

    try:
        flat_exec = pool.execute_batch(flat_tasks)
    finally:
        pool.close()

    per_row_results: list[dict[str, Any]] = []
    grouped_exec: dict[int, list[tuple[Any, Any]]] = defaultdict(list)
    for (row_idx, _cand_idx, parsed), exec_res in zip(flat_meta, flat_exec, strict=True):
        grouped_exec[row_idx].append((parsed, exec_res))

    by_diff: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "ex1": 0, "exk": 0, "exec_ok": 0})
    multi_join = {"n": 0, "ex1": 0, "exk": 0}
    total_ex1 = 0
    total_exk = 0
    total_exec_ok = 0
    total_fmt_ok = 0
    pass_counts: list[int] = []

    for row_idx, row in enumerate(records):
        gold = GoldSignature.from_dict(row["gold_signature"])
        cands = grouped_exec[row_idx]
        first_parsed, first_exec = cands[0]

        cand_matches = [
            match_against_gold(exec_res, gold, float_tol=sandbox_cfg.float_tol)[0]
            for _, exec_res in cands
        ]
        c_success = sum(int(x) for x in cand_matches)
        pass_counts.append(c_success)
        ex1 = int(cand_matches[0])
        exk = int(c_success > 0)
        exec_ok = int(first_exec.ok)
        fmt_ok = int(first_parsed.strict_format_ok)

        total_ex1 += ex1
        total_exk += exk
        total_exec_ok += exec_ok
        total_fmt_ok += fmt_ok

        diff = row.get("difficulty", "unknown")
        by_diff[diff]["n"] += 1
        by_diff[diff]["ex1"] += ex1
        by_diff[diff]["exk"] += exk
        by_diff[diff]["exec_ok"] += exec_ok

        if row.get("complexity_score", 0) >= 4:
            multi_join["n"] += 1
            multi_join["ex1"] += ex1
            multi_join["exk"] += exk

        per_row_results.append(
            {
                "id": row["id"],
                "db_id": row["db_id"],
                "difficulty": diff,
                "complexity_score": row.get("complexity_score", 0),
                "ex1": bool(ex1),
                "exk": bool(exk),
                "num_correct": c_success,
                "exec_ok": bool(exec_ok),
                "strict_format_ok": bool(fmt_ok),
                "pred_sql": first_parsed.sql,
                "gold_sql": row["gold_sql"],
                "error": first_exec.error,
                "latency_ms": round(latencies[row_idx], 2),
            }
        )

    n = len(records)
    sorted_lat = sorted(latencies)
    median_lat = sorted_lat[n // 2] if sorted_lat else 0.0
    pass_curve = {
        f"pass@{m}": round(sum(unbiased_pass_at_k(k, c, m) for c in pass_counts) / n, 4)
        for m in (1, 2, 4, 8, 16)
        if m <= k
    }

    report = {
        "label": label or f"{backend}:{model_name}",
        "backend": backend,
        "model": model_name,
        "adapter": adapter_path,
        "split": split_file.name,
        "num_examples": n,
        "k": k,
        "metrics": {
            "ex_at_1": round(total_ex1 / n, 4),
            f"ex_at_{k}": round(total_exk / n, 4),
            "pass_at_k": pass_curve,
            "valid_sql_rate": round(total_exec_ok / n, 4),
            "strict_format_rate": round(total_fmt_ok / n, 4),
            "multi_join_ex_at_1": round(multi_join["ex1"] / multi_join["n"], 4) if multi_join["n"] else None,
            "median_latency_ms": round(median_lat, 1),
        },
        "by_difficulty": {
            diff: {
                "n": vals["n"],
                "ex_at_1": round(vals["ex1"] / vals["n"], 4),
                "valid_sql_rate": round(vals["exec_ok"] / vals["n"], 4),
            }
            for diff, vals in sorted(by_diff.items())
        },
        "samples": per_row_results,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]Saved eval report to {out_file}[/green]")

    return report


def render_leaderboard(report_paths: list[Path]) -> str:
    """Print a Rich leaderboard table and return a GitHub-flavored Markdown comparison table."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths if p.exists()]
    reports.sort(key=lambda r: r["metrics"]["ex_at_1"], reverse=True)

    table = Table(title="VeriSQL-3B Execution Accuracy Leaderboard", show_lines=True)
    table.add_column("Model / Run", style="bold cyan")
    table.add_column("Split")
    table.add_column("EX@1", justify="right", style="bold green")
    table.add_column("Valid SQL", justify="right")
    table.add_column("Multi-Join EX@1", justify="right")
    table.add_column("Challenging EX@1", justify="right")
    table.add_column("Format OK", justify="right")
    table.add_column("Latency (ms)", justify="right")

    md_lines = [
        "| Model / Run | Split | EX@1 | Valid SQL | Multi-Join EX@1 | Challenging EX@1 | Format OK | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in reports:
        m = r["metrics"]
        chal = r.get("by_difficulty", {}).get("challenging", {}).get("ex_at_1")
        mj = m.get("multi_join_ex_at_1")
        row_cells = [
            r["label"],
            r["split"],
            f"{m['ex_at_1'] * 100:.1f}%",
            f"{m['valid_sql_rate'] * 100:.1f}%",
            f"{mj * 100:.1f}%" if mj is not None else "—",
            f"{chal * 100:.1f}%" if chal is not None else "—",
            f"{m['strict_format_rate'] * 100:.1f}%",
            f"{m['median_latency_ms']:.0f}",
        ]
        table.add_row(*row_cells)
        md_lines.append("| " + " | ".join(row_cells) + " |")

    console.print(table)
    return "\n".join(md_lines)
