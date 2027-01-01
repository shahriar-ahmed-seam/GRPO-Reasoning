"""Multi-backend held-out evaluation harness (Spider-Dev & BIRD Mini-Dev EX@k)."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import httpx
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from verisql.config import SandboxConfig
from verisql.prompts import build_chat_messages, extract_schema_from_messages, parse_completion
from verisql.verifier.sandbox import (
    GoldSignature,
    SQLiteSandboxPool,
    compute_execution_multiset_hash,
    compute_execution_set_hash,
    match_against_gold,
    match_against_gold_bird_set,
)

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


def _prepare_messages(
    row: dict[str, Any],
    strip_evidence: bool = False,
    prompt_style: str = "think_xml",
) -> list[dict[str, str]]:
    if not strip_evidence and prompt_style == "think_xml":
        return row["prompt"]
    schema_text = extract_schema_from_messages(row["prompt"])
    ev = "" if strip_evidence else row.get("evidence", "")
    return build_chat_messages(
        schema_text=schema_text,
        question=row["question"],
        evidence=ev,
        prompt_style=prompt_style,
    )


def _maybe_merge_lora_for_eval(model_name: str, adapter_path: str) -> str:
    """Merge a LoRA adapter into fp16 temporary weights to measure zero-LoRA-overhead vLLM latency."""
    import gc
    import shutil

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir = Path("/tmp/verisql_merged_eval")
    if merged_dir.exists():
        shutil.rmtree(merged_dir, ignore_errors=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, adapter_path)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    del merged, peft_model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return str(merged_dir)


def _generate_vllm(
    records: list[dict[str, Any]],
    model_name: str,
    adapter_path: str | None,
    k: int,
    temperature: float,
    max_tokens: int,
    quantization: str | None = None,
    strip_evidence: bool = False,
    prompt_style: str = "think_xml",
    merge_lora: bool = False,
    tensor_parallel_size: int = 1,
) -> tuple[list[list[str]], list[float], list[list[int]], float]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    effective_model = model_name
    effective_adapter = adapter_path
    if merge_lora and adapter_path:
        effective_model = _maybe_merge_lora_for_eval(model_name, adapter_path)
        effective_adapter = None

    tokenizer = AutoTokenizer.from_pretrained(effective_model)
    max_model_len = max(4096, max_tokens + 3072) if max_tokens > 768 else 4096
    max_prompt_toks = max_model_len - max_tokens - 64
    prompts: list[str] = []
    for r in records:
        msgs = _prepare_messages(r, strip_evidence=strip_evidence, prompt_style=prompt_style)
        ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        tok_ids = tokenizer.encode(ptxt, add_special_tokens=False)
        if len(tok_ids) > max_prompt_toks:
            # Keep system/header + end (Question + instructions) if a massive schema overflows
            head = tok_ids[: max_prompt_toks - 512]
            tail = tok_ids[-512:]
            ptxt = tokenizer.decode(head + tail, skip_special_tokens=False)
        prompts.append(ptxt)

    llm_kwargs: dict[str, Any] = {
        "model": effective_model,
        "dtype": "half",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.85,
        "enable_lora": bool(effective_adapter),
        "tensor_parallel_size": int(tensor_parallel_size),
    }
    if effective_adapter:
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
    lora_req = LoRARequest("verisql_adapter", 1, effective_adapter) if effective_adapter else None

    t0 = time.monotonic()
    outputs = llm.generate(prompts, params, lora_request=lora_req)
    wall_s = time.monotonic() - t0
    avg_ms = (wall_s * 1000.0) / max(len(records), 1)
    completions = [[cand.text for cand in req_out.outputs] for req_out in outputs]
    tok_counts = [[len(cand.token_ids) for cand in req_out.outputs] for req_out in outputs]
    latencies = [avg_ms] * len(records)
    return completions, latencies, tok_counts, wall_s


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
    strip_evidence: bool = False,
    prompt_style: str = "think_xml",
    merge_lora: bool = False,
    tensor_parallel_size: int = 1,
) -> dict[str, Any]:
    """Run execution-verified evaluation on Spider-Dev, BIRD, or a custom JSONL split."""
    split_file = Path(split_path)
    root = Path(bundle_dir)
    records = _load_jsonl(split_file)
    if limit is not None and limit > 0:
        records = records[:limit]
    if not records:
        raise ValueError(f"No evaluation records found in {split_file}")

    wall_s = 0.0
    if backend == "gold":
        completions_per_row = [[f"<think>\nGold reference SQL.\n</think>\n<sql>\n{r['gold_sql']}\n</sql>"] * k for r in records]
        latencies = [0.1] * len(records)
        tok_counts = [[max(1, len(c.split())) for c in comps] for comps in completions_per_row]
        wall_s = 0.001 * len(records)
    elif backend == "vllm":
        completions_per_row, latencies, tok_counts, wall_s = _generate_vllm(
            records,
            model_name,
            adapter_path,
            k,
            temperature,
            max_tokens,
            quantization=quantization,
            strip_evidence=strip_evidence,
            prompt_style=prompt_style,
            merge_lora=merge_lora,
            tensor_parallel_size=tensor_parallel_size,
        )
    elif backend == "ollama":
        t0 = time.monotonic()
        completions_per_row, latencies = _generate_ollama(records, model_name, k, temperature, max_tokens)
        wall_s = time.monotonic() - t0
        tok_counts = [[max(1, len(c.split())) for c in comps] for comps in completions_per_row]
    elif backend == "openai":
        t0 = time.monotonic()
        completions_per_row, latencies = _generate_openai_api(
            records, model_name, k, temperature, max_tokens, base_url=base_url, api_key=api_key
        )
        wall_s = time.monotonic() - t0
        tok_counts = [[max(1, len(c.split())) for c in comps] for comps in completions_per_row]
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
    gold_tasks: list[tuple[Path, str]] = []
    gold_task_rows: list[int] = []

    for row_idx, (row, comps) in enumerate(zip(records, completions_per_row, strict=True)):
        gold_sig_dict = row["gold_signature"]
        if not gold_sig_dict.get("set_hash"):
            gold_tasks.append((root / row["db_rel_path"], row["gold_sql"]))
            gold_task_rows.append(row_idx)
        for cand_idx, comp in enumerate(comps):
            parsed = parse_completion(comp)
            flat_tasks.append((root / row["db_rel_path"], parsed.sql))
            flat_meta.append((row_idx, cand_idx, parsed))

    try:
        flat_exec = pool.execute_batch(flat_tasks)
        gold_exec = pool.execute_batch(gold_tasks) if gold_tasks else []
    finally:
        pool.close()

    computed_gold_set_hashes: dict[int, str] = {}
    for r_idx, g_res in zip(gold_task_rows, gold_exec, strict=True):
        computed_gold_set_hashes[r_idx] = compute_execution_set_hash(g_res, float_tol=sandbox_cfg.float_tol)

    per_row_results: list[dict[str, Any]] = []
    grouped_exec: dict[int, list[tuple[Any, Any]]] = defaultdict(list)
    for (row_idx, _cand_idx, parsed), exec_res in zip(flat_meta, flat_exec, strict=True):
        grouped_exec[row_idx].append((parsed, exec_res))

    by_diff: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "ex1": 0, "set_ex1": 0, "exk": 0, "exec_ok": 0}
    )
    multi_join = {"n": 0, "ex1": 0, "set_ex1": 0, "exk": 0}
    total_ex1 = 0
    total_set_ex1 = 0
    total_strict_only_ex1 = 0
    total_exk = 0
    total_set_exk = 0
    total_maj_k = 0
    total_set_maj_k = 0
    total_exec_ok = 0
    total_fmt_ok = 0
    pass_counts: list[int] = []
    set_pass_counts: list[int] = []
    first_tok_lengths: list[int] = []
    all_tok_total = 0
    trunc_hits = 0

    for row_idx, row in enumerate(records):
        gold = GoldSignature.from_dict(row["gold_signature"])
        gold_set_hash = gold.set_hash or computed_gold_set_hashes.get(row_idx, "")
        cands = grouped_exec[row_idx]
        first_parsed, first_exec = cands[0]
        row_toks = tok_counts[row_idx]
        first_tok = row_toks[0] if row_toks else 0
        first_tok_lengths.append(first_tok)
        all_tok_total += sum(row_toks)
        if first_tok >= max_tokens - 1:
            trunc_hits += 1

        cand_matches = [
            match_against_gold(exec_res, gold, float_tol=sandbox_cfg.float_tol)[0]
            for _, exec_res in cands
        ]
        cand_set_matches = [
            match_against_gold_bird_set(exec_res, gold_set_hash, float_tol=sandbox_cfg.float_tol)
            if gold_set_hash
            else cand_matches[i]
            for i, (_, exec_res) in enumerate(cands)
        ]

        # Execution-Guided Majority Voting (Maj@k): pick plurality non-error execution signature
        vote_multi: Counter[str] = Counter()
        vote_multi_rep: dict[str, int] = {}
        vote_set: Counter[str] = Counter()
        vote_set_rep: dict[str, int] = {}
        for i, (_, exec_res) in enumerate(cands):
            if exec_res.ok:
                mh = compute_execution_multiset_hash(
                    exec_res, ordered=gold.order_sensitive, float_tol=sandbox_cfg.float_tol
                )
                sh = compute_execution_set_hash(exec_res, float_tol=sandbox_cfg.float_tol)
                if mh:
                    vote_multi[mh] += 1
                    vote_multi_rep.setdefault(mh, i)
                if sh:
                    vote_set[sh] += 1
                    vote_set_rep.setdefault(sh, i)

        maj_idx = vote_multi_rep[vote_multi.most_common(1)[0][0]] if vote_multi else 0
        set_maj_idx = vote_set_rep[vote_set.most_common(1)[0][0]] if vote_set else 0

        c_success = sum(int(x) for x in cand_matches)
        c_set_success = sum(int(x) for x in cand_set_matches)
        pass_counts.append(c_success)
        set_pass_counts.append(c_set_success)

        ex1 = int(cand_matches[0])
        set_ex1 = int(cand_set_matches[0])
        strict_only_ex1 = int(cand_matches[0] and first_parsed.strict_format_ok)
        exk = int(c_success > 0)
        set_exk = int(c_set_success > 0)
        maj_ok = int(cand_matches[maj_idx])
        set_maj_ok = int(cand_set_matches[set_maj_idx])
        exec_ok = int(first_exec.ok)
        fmt_ok = int(first_parsed.strict_format_ok)

        total_ex1 += ex1
        total_set_ex1 += set_ex1
        total_strict_only_ex1 += strict_only_ex1
        total_exk += exk
        total_set_exk += set_exk
        total_maj_k += maj_ok
        total_set_maj_k += set_maj_ok
        total_exec_ok += exec_ok
        total_fmt_ok += fmt_ok

        diff = row.get("difficulty", "unknown")
        by_diff[diff]["n"] += 1
        by_diff[diff]["ex1"] += ex1
        by_diff[diff]["set_ex1"] += set_ex1
        by_diff[diff]["exk"] += exk
        by_diff[diff]["exec_ok"] += exec_ok

        if row.get("complexity_score", 0) >= 4:
            multi_join["n"] += 1
            multi_join["ex1"] += ex1
            multi_join["set_ex1"] += set_ex1
            multi_join["exk"] += exk

        per_row_results.append(
            {
                "row_idx": row_idx,
                "id": row["id"],
                "db_id": row["db_id"],
                "difficulty": diff,
                "complexity_score": row.get("complexity_score", 0),
                "ex1": bool(ex1),
                "bird_set_ex1": bool(set_ex1),
                "strict_only_ex1": bool(strict_only_ex1),
                "exk": bool(exk),
                "bird_set_exk": bool(set_exk),
                "maj_ok": bool(maj_ok),
                "bird_set_maj_ok": bool(set_maj_ok),
                "num_correct": c_success,
                "num_bird_set_correct": c_set_success,
                "exec_ok": bool(exec_ok),
                "strict_format_ok": bool(fmt_ok),
                "extraction_mode": first_parsed.extraction_mode,
                "output_tokens": first_tok,
                "pred_sql": first_parsed.sql,
                "gold_sql": row["gold_sql"],
                "error": first_exec.error,
                "latency_ms": round(latencies[row_idx], 2),
            }
        )

    n = len(records)
    sorted_lat = sorted(latencies)
    median_lat = sorted_lat[n // 2] if sorted_lat else 0.0
    sorted_tok = sorted(first_tok_lengths)
    median_tok = sorted_tok[n // 2] if sorted_tok else 0
    mean_tok = sum(first_tok_lengths) / max(n, 1)
    tok_per_sec = all_tok_total / max(wall_s, 1e-6)

    pass_curve = {
        f"pass@{m}": round(sum(unbiased_pass_at_k(k, c, m) for c in pass_counts) / n, 4)
        for m in (1, 2, 4, 8, 16)
        if m <= k
    }
    bird_set_pass_curve = {
        f"pass@{m}": round(sum(unbiased_pass_at_k(k, c, m) for c in set_pass_counts) / n, 4)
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
        "max_tokens": max_tokens,
        "strip_evidence": strip_evidence,
        "prompt_style": prompt_style,
        "merge_lora": merge_lora,
        "metrics": {
            "ex_at_1": round(total_ex1 / n, 4),
            "bird_set_ex_at_1": round(total_set_ex1 / n, 4),
            "strict_only_ex_at_1": round(total_strict_only_ex1 / n, 4),
            f"ex_at_{k}": round(total_exk / n, 4),
            f"bird_set_ex_at_{k}": round(total_set_exk / n, 4),
            f"maj_at_{k}": round(total_maj_k / n, 4),
            f"bird_set_maj_at_{k}": round(total_set_maj_k / n, 4),
            "pass_at_k": pass_curve,
            "bird_set_pass_at_k": bird_set_pass_curve,
            "valid_sql_rate": round(total_exec_ok / n, 4),
            "strict_format_rate": round(total_fmt_ok / n, 4),
            "multi_join_ex_at_1": round(multi_join["ex1"] / multi_join["n"], 4) if multi_join["n"] else None,
            "multi_join_bird_set_ex_at_1": (
                round(multi_join["set_ex1"] / multi_join["n"], 4) if multi_join["n"] else None
            ),
            "median_latency_ms": round(median_lat, 1),
            "mean_output_tokens": round(mean_tok, 1),
            "median_output_tokens": int(median_tok),
            "max_token_truncation_rate": round(trunc_hits / n, 4),
            "tokens_per_sec": round(tok_per_sec, 1),
            "total_wall_seconds": round(wall_s, 2),
        },
        "by_difficulty": {
            diff: {
                "n": vals["n"],
                "ex_at_1": round(vals["ex1"] / vals["n"], 4),
                "bird_set_ex_at_1": round(vals["set_ex1"] / vals["n"], 4),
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
