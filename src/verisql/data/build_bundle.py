"""Build a compact, pre-indexed read-only SQLite dataset bundle for Spider + BIRD-SQL.

Produces a self-contained directory ready to upload as a Kaggle Dataset
(mounted read-only at /kaggle/input/verisql-sqlite-bundle):
  - databases/<source>/<db_id>/<db_id>.sqlite
  - schemas.json
  - master_train.jsonl
  - eval_spider_dev.jsonl
  - eval_bird_minidev.jsonl
  - eval_val_150.jsonl
  - bundle_manifest.json
"""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from tqdm import tqdm

from verisql.config import SandboxConfig
from verisql.prompts import build_chat_messages, serialize_sqlite_schema
from verisql.verifier.sandbox import build_gold_signature, inspect_sql_ast

console = Console()


@dataclass
class RawSQLExample:
    example_id: str
    source: str  # "spider_train" | "spider_dev" | "bird_train" | "bird_minidev"
    db_id: str
    db_path: Path
    question: str
    gold_sql: str
    evidence: str = ""
    difficulty: str = "unknown"


def _copy_database_file(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    if not dst_db.exists() or dst_db.stat().st_size != src_db.stat().st_size:
        shutil.copy2(src_db, dst_db)


def _download_spider_databases(cache_dir: Path) -> Path:
    """Download Spider SQLite databases from Hugging Face mirror HAL-9001/spider-databases."""
    from huggingface_hub import hf_hub_download

    extract_root = cache_dir / "spider_raw"
    marker = extract_root / ".extracted"
    if marker.exists():
        return extract_root

    extract_root.mkdir(parents=True, exist_ok=True)
    console.print("[cyan]Downloading Spider SQLite archives from HF (HAL-9001/spider-databases)...[/cyan]")
    zip_path = hf_hub_download(
        repo_id="HAL-9001/spider-databases",
        filename="spider_data.zip",
        repo_type="dataset",
        local_dir=str(cache_dir / "hf_downloads"),
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)
    marker.write_text("ok", encoding="utf-8")
    return extract_root


BIRD_MINIDEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
BIRD_FULLDEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
SPIDER_DK_URL = "https://raw.githubusercontent.com/ygan/Spider-DK/master/Spider-DK.json"
SPIDER_SYN_URL = "https://raw.githubusercontent.com/ygan/Spider-Syn/master/Spider-Syn/dev.json"
SPIDER_REALISTIC_URL = "https://huggingface.co/datasets/aherntech/spider-realistic/resolve/main/dev.json"


def _download_bird_minidev(cache_dir: Path) -> tuple[Path, Path]:
    """Download official BIRD Mini-Dev SQLite archive (~800 MB) and locate JSON + DB root."""
    extract_root = cache_dir / "bird_minidev_raw"
    marker = extract_root / ".extracted"
    zip_path = cache_dir / "minidev.zip"

    if not marker.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not zip_path.exists():
            console.print(f"[cyan]Downloading BIRD Mini-Dev SQLite archive ({BIRD_MINIDEV_URL})...[/cyan]")
            urllib.request.urlretrieve(BIRD_MINIDEV_URL, zip_path)
        extract_root.mkdir(parents=True, exist_ok=True)
        console.print("[cyan]Extracting BIRD Mini-Dev SQLite databases...[/cyan]")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)
        marker.write_text("ok", encoding="utf-8")

    json_candidates = list(extract_root.rglob("mini_dev_sqlite.json"))
    if not json_candidates:
        raise FileNotFoundError(f"mini_dev_sqlite.json not found inside {extract_root}")
    json_path = json_candidates[0]

    db_dirs = [p for p in extract_root.rglob("dev_databases") if p.is_dir()]
    db_root = db_dirs[0] if db_dirs else json_path.parent
    return json_path, db_root


def _locate_db_file(search_roots: list[Path], db_id: str) -> Path | None:
    candidates = [
        f"{db_id}/{db_id}.sqlite",
        f"database/{db_id}/{db_id}.sqlite",
        f"spider_data/database/{db_id}/{db_id}.sqlite",
        f"spider_data/test_database/{db_id}/{db_id}.sqlite",
        f"train_databases/{db_id}/{db_id}.sqlite",
        f"dev_databases/{db_id}/{db_id}.sqlite",
        f"minidev/MINIDEV/dev_databases/{db_id}/{db_id}.sqlite",
        f"{db_id}.sqlite",
    ]
    for root in search_roots:
        for rel in candidates:
            p = root / rel
            if p.exists() and p.is_file():
                return p
    return None


def _load_spider_examples(spider_root: Path) -> tuple[list[RawSQLExample], list[RawSQLExample]]:
    from datasets import load_dataset

    ds = load_dataset("xlangai/spider")
    search_roots = [spider_root, spider_root / "spider_data"]

    def _convert(split_name: str, source_tag: str) -> list[RawSQLExample]:
        out: list[RawSQLExample] = []
        for idx, row in enumerate(ds[split_name]):
            db_id = row["db_id"]
            db_file = _locate_db_file(search_roots, db_id)
            if db_file is None:
                continue
            out.append(
                RawSQLExample(
                    example_id=f"{source_tag}_{idx:05d}",
                    source=source_tag,
                    db_id=db_id,
                    db_path=db_file,
                    question=row["question"],
                    gold_sql=row["query"],
                    evidence="",
                    difficulty="unknown",
                )
            )
        return out

    return _convert("train", "spider_train"), _convert("validation", "spider_dev")


def _load_bird_json_examples(
    json_path: Path,
    db_root: Path,
    source_tag: str,
) -> list[RawSQLExample]:
    records = json.loads(json_path.read_text(encoding="utf-8"))
    out: list[RawSQLExample] = []
    for idx, row in enumerate(records):
        db_id = row["db_id"]
        db_file = _locate_db_file([db_root], db_id)
        if db_file is None:
            continue
        qid = row.get("question_id", idx)
        out.append(
            RawSQLExample(
                example_id=f"{source_tag}_{idx:05d}_q{qid}",
                source=source_tag,
                db_id=db_id,
                db_path=db_file,
                question=row["question"],
                gold_sql=row.get("SQL") or row.get("query") or "",
                evidence=row.get("evidence", ""),
                difficulty=row.get("difficulty", "moderate"),
            )
        )
    return out


def _process_examples(
    examples: list[RawSQLExample],
    bundle_dir: Path,
    max_db_size_mb: int,
    sample_rows: int,
    max_cell_chars: int,
    sandbox_cfg: SandboxConfig,
    schema_cache: dict[str, dict[str, Any]],
    unfiltered_eval: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    stats = {"total": len(examples), "kept": 0, "skipped_size": 0, "skipped_gold_exec": 0}
    max_bytes = max_db_size_mb * 1024 * 1024
    eff_sandbox = (
        SandboxConfig(max_workers=sandbox_cfg.max_workers, max_vm_steps=100_000_000, timeout_seconds=30.0)
        if unfiltered_eval
        else sandbox_cfg
    )

    for ex in tqdm(examples, desc=f"Indexing {examples[0].source if examples else 'empty'}"):
        if not unfiltered_eval and ex.db_path.stat().st_size > max_bytes:
            stats["skipped_size"] += 1
            continue

        rel_db = f"databases/{ex.source.split('_')[0]}/{ex.db_id}/{ex.db_id}.sqlite"
        dst_db = bundle_dir / rel_db
        _copy_database_file(ex.db_path, dst_db)

        if rel_db not in schema_cache:
            schema_text, table_names = serialize_sqlite_schema(
                dst_db,
                sample_rows=sample_rows,
                max_cell_chars=max_cell_chars,
            )
            schema_cache[rel_db] = {
                "db_id": ex.db_id,
                "schema_text": schema_text,
                "tables": table_names,
                "size_mb": round(dst_db.stat().st_size / (1024 * 1024), 3),
            }

        schema_info = schema_cache[rel_db]
        ast_info = inspect_sql_ast(ex.gold_sql, allowed_tables=schema_info["tables"])
        gold_sig, exec_res = build_gold_signature(dst_db, ex.gold_sql, sandbox_cfg=eff_sandbox)
        if not unfiltered_eval and (gold_sig is None or not exec_res.ok or not ast_info.is_valid_sql):
            stats["skipped_gold_exec"] += 1
            continue
        if gold_sig is None:
            from verisql.verifier.sandbox import GoldSignature

            gold_sig = GoldSignature(
                order_sensitive=False,
                col_count=0,
                row_count=0,
                result_hash="UNEXECUTABLE_GOLD",
                unordered_hash="UNEXECUTABLE_GOLD",
                gold_vm_steps=0,
                gold_uses_star=False,
                sample_value_tokens=(),
                set_hash="UNEXECUTABLE_GOLD",
            )

        # Infer hardness bucket if not explicitly labeled (Spider lacks difficulty tag)
        difficulty = ex.difficulty
        if difficulty == "unknown":
            if ast_info.complexity_score >= 5:
                difficulty = "challenging"
            elif ast_info.complexity_score >= 2:
                difficulty = "moderate"
            else:
                difficulty = "simple"

        messages = build_chat_messages(
            schema_text=schema_info["schema_text"],
            question=ex.question,
            evidence=ex.evidence,
        )

        records.append(
            {
                "id": ex.example_id,
                "source": ex.source,
                "db_id": ex.db_id,
                "db_rel_path": rel_db,
                "question": ex.question,
                "evidence": ex.evidence,
                "gold_sql": ex.gold_sql.strip(),
                "difficulty": difficulty,
                "complexity_score": ast_info.complexity_score,
                "allowed_tables": schema_info["tables"],
                "gold_signature": gold_sig.to_dict(),
                "prompt": messages,
            }
        )
        stats["kept"] += 1

    return records, stats


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _stratified_val_slice(
    spider_dev: list[dict[str, Any]],
    bird_minidev: list[dict[str, Any]],
    target_size: int = 150,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    if bird_minidev:
        n_bird = min(len(bird_minidev), target_size // 2)
        n_spider = min(len(spider_dev), target_size - n_bird)
        pool.extend(rng.sample(bird_minidev, n_bird))
        pool.extend(rng.sample(spider_dev, n_spider))
    else:
        pool.extend(rng.sample(spider_dev, min(len(spider_dev), target_size)))
    rng.shuffle(pool)
    return pool


def build_synthetic_smoke_bundle(bundle_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Create a fast offline multi-table SQLite bundle for end-to-end tests and demos."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tmp_db = bundle_dir / "_tmp_company_ops.sqlite"
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT NOT NULL,
            budget REAL NOT NULL,
            region TEXT NOT NULL
        );
        CREATE TABLE employees (
            emp_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
            salary REAL NOT NULL,
            hire_year INTEGER NOT NULL,
            role TEXT NOT NULL
        );
        CREATE TABLE projects (
            proj_id INTEGER PRIMARY KEY,
            proj_name TEXT NOT NULL,
            dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
            status TEXT NOT NULL,
            cost REAL NOT NULL
        );
        CREATE TABLE assignments (
            emp_id INTEGER NOT NULL REFERENCES employees(emp_id),
            proj_id INTEGER NOT NULL REFERENCES projects(proj_id),
            hours_logged INTEGER NOT NULL,
            PRIMARY KEY (emp_id, proj_id)
        );

        INSERT INTO departments VALUES
            (1, 'AI Research', 1200000.0, 'US-West'),
            (2, 'Platform Infra', 950000.0, 'US-East'),
            (3, 'Applied Data', 700000.0, 'EU-Central'),
            (4, 'Security', 600000.0, 'US-West');

        INSERT INTO employees VALUES
            (101, 'Ada Lovelace', 1, 210000.0, 2022, 'Staff'),
            (102, 'Alan Turing', 1, 230000.0, 2021, 'Principal'),
            (103, 'Grace Hopper', 2, 195000.0, 2020, 'Principal'),
            (104, 'Linus Torvalds', 2, 185000.0, 2023, 'Senior'),
            (105, 'Margaret Hamilton', 3, 175000.0, 2021, 'Staff'),
            (106, 'Katherine Johnson', 3, 165000.0, 2024, 'Senior'),
            (107, 'Whitfield Diffie', 4, 190000.0, 2022, 'Staff'),
            (108, 'Barbara Liskov', 1, 180000.0, 2024, 'Senior');

        INSERT INTO projects VALUES
            (10, 'VeriSQL-RL', 1, 'active', 320000.0),
            (11, 'Kernel-Flash', 2, 'active', 410000.0),
            (12, 'ZeroTrust-Mesh', 4, 'completed', 290000.0),
            (13, 'Lakehouse-v2', 3, 'active', 250000.0),
            (14, 'Legacy-ETL', 3, 'completed', 140000.0);

        INSERT INTO assignments VALUES
            (101, 10, 140),
            (102, 10, 180),
            (108, 10, 95),
            (103, 11, 160),
            (104, 11, 120),
            (105, 13, 130),
            (106, 13, 110),
            (105, 14, 70),
            (107, 12, 150),
            (101, 11, 45);
        """
    )
    conn.commit()
    conn.close()

    qa_pairs = [
        (
            "List each department name and its average employee salary, ordered from highest to lowest average salary.",
            "SELECT d.dept_name, AVG(e.salary) AS avg_salary FROM departments d JOIN employees e ON d.dept_id = e.dept_id GROUP BY d.dept_id, d.dept_name ORDER BY avg_salary DESC",
            "Average salary per department requires grouping by department.",
            "moderate",
        ),
        (
            "Which employees have logged more than 150 total hours across all projects? Return their full names and total hours.",
            "SELECT e.full_name, SUM(a.hours_logged) AS total_hours FROM employees e JOIN assignments a ON e.emp_id = a.emp_id GROUP BY e.emp_id, e.full_name HAVING SUM(a.hours_logged) > 150 ORDER BY total_hours DESC",
            "Sum hours_logged across all project assignments per employee.",
            "challenging",
        ),
        (
            "Find the names of employees who work on at least one project belonging to a different department than their own.",
            "SELECT DISTINCT e.full_name FROM employees e JOIN assignments a ON e.emp_id = a.emp_id JOIN projects p ON a.proj_id = p.proj_id WHERE e.dept_id != p.dept_id",
            "Cross-department collaboration means employee.dept_id != project.dept_id.",
            "challenging",
        ),
        (
            "Return the total active project cost per region for regions whose total active project cost exceeds 300000.",
            "SELECT d.region, SUM(p.cost) AS active_cost FROM departments d JOIN projects p ON d.dept_id = p.dept_id WHERE p.status = 'active' GROUP BY d.region HAVING SUM(p.cost) > 300000",
            "Filter projects where status = 'active'.",
            "challenging",
        ),
        (
            "How many employees are in each department?",
            "SELECT d.dept_name, COUNT(e.emp_id) FROM departments d LEFT JOIN employees e ON d.dept_id = e.dept_id GROUP BY d.dept_id, d.dept_name",
            "",
            "simple",
        ),
        (
            "Which project has the highest total logged hours, and what is that total?",
            "SELECT p.proj_name, SUM(a.hours_logged) AS total_hours FROM projects p JOIN assignments a ON p.proj_id = a.proj_id GROUP BY p.proj_id, p.proj_name ORDER BY total_hours DESC LIMIT 1",
            "",
            "moderate",
        ),
        (
            "Find the department with the highest ratio of total project cost to department budget.",
            "SELECT d.dept_name, SUM(p.cost) * 1.0 / d.budget AS cost_ratio FROM departments d JOIN projects p ON d.dept_id = p.dept_id GROUP BY d.dept_id, d.dept_name, d.budget ORDER BY cost_ratio DESC LIMIT 1",
            "Cost ratio = SUM(project cost) / department budget.",
            "challenging",
        ),
        (
            "List full names of Staff or Principal engineers hired before 2023 in US-West departments.",
            "SELECT e.full_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE e.role IN ('Staff', 'Principal') AND e.hire_year < 2023 AND d.region = 'US-West'",
            "",
            "moderate",
        ),
    ]

    raw_train: list[RawSQLExample] = []
    raw_dev: list[RawSQLExample] = []
    for idx, (q, sql, ev, diff) in enumerate(qa_pairs):
        ex = RawSQLExample(
            example_id=f"synthetic_{idx:03d}",
            source="synthetic_train" if idx < 5 else "synthetic_dev",
            db_id="company_ops",
            db_path=tmp_db,
            question=q,
            gold_sql=sql,
            evidence=ev,
            difficulty=diff,
        )
        if idx < 5:
            raw_train.append(ex)
        else:
            raw_dev.append(ex)

    schema_cache: dict[str, dict[str, Any]] = {}
    sandbox_cfg = SandboxConfig(max_workers=1)
    train_recs, train_stats = _process_examples(
        raw_train, bundle_dir, 150, 2, 48, sandbox_cfg, schema_cache
    )
    dev_recs, dev_stats = _process_examples(
        raw_dev, bundle_dir, 150, 2, 48, sandbox_cfg, schema_cache
    )
    tmp_db.unlink(missing_ok=True)

    _write_jsonl(bundle_dir / "master_train.jsonl", train_recs)
    _write_jsonl(bundle_dir / "eval_spider_dev.jsonl", dev_recs)
    _write_jsonl(bundle_dir / "eval_bird_minidev.jsonl", [])
    _write_jsonl(bundle_dir / "eval_val_150.jsonl", dev_recs)
    (bundle_dir / "schemas.json").write_text(json.dumps(schema_cache, indent=2), encoding="utf-8")

    manifest = {
        "mode": "synthetic_smoke",
        "seed": seed,
        "train_stats": train_stats,
        "dev_stats": dev_stats,
        "num_databases": len(schema_cache),
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_bundle(
    output_dir: str | Path,
    cache_dir: str | Path = "data/cache",
    spider_db_dir: str | Path | None = None,
    bird_train_json: str | Path | None = None,
    bird_train_db_dir: str | Path | None = None,
    bird_minidev_json: str | Path | None = None,
    bird_minidev_db_dir: str | Path | None = None,
    include_bird_minidev: bool = False,
    max_db_size_mb: int = 150,
    sample_rows: int = 2,
    max_cell_chars: int = 48,
    val_eval_size: int = 150,
    synthetic_smoke: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the complete read-only SQLite bundle with precomputed gold execution signatures."""
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    if synthetic_smoke:
        return build_synthetic_smoke_bundle(bundle_dir, seed=seed)

    cache_path = Path(cache_dir)
    spider_root = Path(spider_db_dir) if spider_db_dir else _download_spider_databases(cache_path)
    spider_train_raw, spider_dev_raw = _load_spider_examples(spider_root)

    bird_train_raw: list[RawSQLExample] = []
    if bird_train_json and bird_train_db_dir:
        bird_train_raw = _load_bird_json_examples(
            Path(bird_train_json), Path(bird_train_db_dir), "bird_train"
        )

    bird_minidev_raw: list[RawSQLExample] = []
    if include_bird_minidev and not (bird_minidev_json and bird_minidev_db_dir):
        bird_minidev_json, bird_minidev_db_dir = _download_bird_minidev(cache_path)
    if bird_minidev_json and bird_minidev_db_dir:
        bird_minidev_raw = _load_bird_json_examples(
            Path(bird_minidev_json), Path(bird_minidev_db_dir), "bird_minidev"
        )

    schema_cache: dict[str, dict[str, Any]] = {}
    sandbox_cfg = SandboxConfig()

    train_recs, spider_train_stats = _process_examples(
        spider_train_raw, bundle_dir, max_db_size_mb, sample_rows, max_cell_chars, sandbox_cfg, schema_cache
    )
    bird_train_stats = {"total": 0, "kept": 0, "skipped_size": 0, "skipped_gold_exec": 0}
    if bird_train_raw:
        b_recs, bird_train_stats = _process_examples(
            bird_train_raw, bundle_dir, max_db_size_mb, sample_rows, max_cell_chars, sandbox_cfg, schema_cache
        )
        train_recs.extend(b_recs)

    spider_dev_recs, spider_dev_stats = _process_examples(
        spider_dev_raw, bundle_dir, max_db_size_mb, sample_rows, max_cell_chars, sandbox_cfg, schema_cache
    )
    bird_dev_recs: list[dict[str, Any]] = []
    bird_dev_stats = {"total": 0, "kept": 0, "skipped_size": 0, "skipped_gold_exec": 0}
    if bird_minidev_raw:
        bird_dev_recs, bird_dev_stats = _process_examples(
            bird_minidev_raw, bundle_dir, max_db_size_mb, sample_rows, max_cell_chars, sandbox_cfg, schema_cache
        )

    val_slice = _stratified_val_slice(spider_dev_recs, bird_dev_recs, target_size=val_eval_size, seed=seed)

    _write_jsonl(bundle_dir / "master_train.jsonl", train_recs)
    _write_jsonl(bundle_dir / "eval_spider_dev.jsonl", spider_dev_recs)
    _write_jsonl(bundle_dir / "eval_bird_minidev.jsonl", bird_dev_recs)
    _write_jsonl(bundle_dir / "eval_val_150.jsonl", val_slice)
    (bundle_dir / "schemas.json").write_text(json.dumps(schema_cache, indent=2), encoding="utf-8")

    manifest = {
        "mode": "full",
        "seed": seed,
        "max_db_size_mb": max_db_size_mb,
        "counts": {
            "master_train": len(train_recs),
            "eval_spider_dev": len(spider_dev_recs),
            "eval_bird_minidev": len(bird_dev_recs),
            "eval_val_150": len(val_slice),
            "num_databases": len(schema_cache),
        },
        "stats": {
            "spider_train": spider_train_stats,
            "bird_train": bird_train_stats,
            "spider_dev": spider_dev_stats,
            "bird_minidev": bird_dev_stats,
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    console.print(f"[green]Bundle built successfully at {bundle_dir}[/green]")
    return manifest


def build_full_bird_dev_eval(
    cache_dir: str | Path = "/tmp/bird_fulldev_cache",
    output_dir: str | Path = "/tmp/bird_fulldev_bundle",
) -> Path:
    """Download and index the complete unmodified official BIRD-Dev split (n = 1,534, 11 DBs)."""
    cdir = Path(cache_dir)
    odir = Path(output_dir)
    out_jsonl = odir / "eval_bird_dev_1534.jsonl"
    if out_jsonl.exists() and out_jsonl.stat().st_size > 100_000:
        return out_jsonl

    extract_root = cdir / "bird_dev_raw"
    marker = extract_root / ".extracted_all"
    zip_path = cdir / "dev.zip"
    if not marker.exists():
        cdir.mkdir(parents=True, exist_ok=True)
        if not zip_path.exists():
            console.print(f"[cyan]Downloading official BIRD-Dev archive ({BIRD_FULLDEV_URL})...[/cyan]")
            urllib.request.urlretrieve(BIRD_FULLDEV_URL, zip_path)
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)
        # Extract nested dev_databases.zip inside dev_20240627/
        for nested_zip in sorted(extract_root.rglob("*.zip")):
            console.print(f"[cyan]Extracting nested archive {nested_zip.name}...[/cyan]")
            with zipfile.ZipFile(nested_zip, "r") as nzf:
                nzf.extractall(nested_zip.parent)
        marker.write_text("ok", encoding="utf-8")

    dev_jsons = [
        p
        for p in sorted(extract_root.rglob("dev.json"))
        if "__MACOSX" not in str(p) and not p.name.startswith(".")
    ]
    if not dev_jsons:
        raise FileNotFoundError(f"dev.json not found inside {extract_root}")
    json_path = dev_jsons[0]
    db_dirs = [p for p in sorted(extract_root.rglob("dev_databases")) if p.is_dir() and "__MACOSX" not in str(p)]
    db_root = db_dirs[0] if db_dirs else json_path.parent

    raw_examples = _load_bird_json_examples(json_path, db_root, "bird_dev")
    odir.mkdir(parents=True, exist_ok=True)
    schema_cache: dict[str, dict[str, Any]] = {}
    heavy_cfg = SandboxConfig(max_workers=4, max_vm_steps=100_000_000, timeout_seconds=30.0)
    recs, stats = _process_examples(
        raw_examples,
        odir,
        max_db_size_mb=10_000,
        sample_rows=2,
        max_cell_chars=48,
        sandbox_cfg=heavy_cfg,
        schema_cache=schema_cache,
        unfiltered_eval=True,
    )
    _write_jsonl(out_jsonl, recs)
    (odir / "bird_dev_1534_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    console.print(f"[green]Indexed official BIRD-Dev: {stats} -> {out_jsonl}[/green]")
    return out_jsonl


def build_spider_full_and_ood_evals(
    cache_dir: str | Path = "/tmp/spider_ood_cache",
    output_dir: str | Path = "/tmp/spider_ood_bundle",
) -> dict[str, Path]:
    """Download and index unfiltered Spider-Dev (1,034) plus Spider-DK (535), Spider-Syn (1,034), and Spider-Realistic (508)."""
    cdir = Path(cache_dir)
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    spider_root = _download_spider_databases(cdir)
    _, spider_dev_raw = _load_spider_examples(spider_root)
    search_roots = [spider_root, spider_root / "spider_data"]

    schema_cache: dict[str, dict[str, Any]] = {}
    heavy_cfg = SandboxConfig(max_workers=4, max_vm_steps=100_000_000, timeout_seconds=30.0)

    outputs: dict[str, Path] = {}
    dev1034_path = odir / "eval_spider_dev_1034.jsonl"
    dev_recs, dev_stats = _process_examples(
        spider_dev_raw,
        odir,
        max_db_size_mb=10_000,
        sample_rows=2,
        max_cell_chars=48,
        sandbox_cfg=heavy_cfg,
        schema_cache=schema_cache,
        unfiltered_eval=True,
    )
    _write_jsonl(dev1034_path, dev_recs)
    outputs["spider1034"] = dev1034_path
    console.print(f"[green]Indexed unfiltered Spider-Dev (1,034): {dev_stats}[/green]")

    ood_specs = [
        ("spider_dk", SPIDER_DK_URL, "question"),
        ("spider_syn", SPIDER_SYN_URL, "SpiderSynQuestion"),
        ("spider_realistic", SPIDER_REALISTIC_URL, "question"),
    ]
    for tag, url, q_key in ood_specs:
        raw_json_file = cdir / f"{tag}.json"
        if not raw_json_file.exists():
            urllib.request.urlretrieve(url, raw_json_file)
        items = json.loads(raw_json_file.read_text(encoding="utf-8"))
        examples: list[RawSQLExample] = []
        for idx, row in enumerate(items):
            db_id = row["db_id"]
            db_file = _locate_db_file(search_roots, db_id)
            if db_file is None:
                continue
            examples.append(
                RawSQLExample(
                    example_id=f"{tag}_{idx:05d}",
                    source="spider_ood",
                    db_id=db_id,
                    db_path=db_file,
                    question=row[q_key],
                    gold_sql=row["query"],
                    evidence="",
                    difficulty="unknown",
                )
            )
        out_p = odir / f"eval_{tag}.jsonl"
        recs, st = _process_examples(
            examples,
            odir,
            max_db_size_mb=10_000,
            sample_rows=2,
            max_cell_chars=48,
            sandbox_cfg=heavy_cfg,
            schema_cache=schema_cache,
            unfiltered_eval=True,
        )
        _write_jsonl(out_p, recs)
        outputs[tag] = out_p
        console.print(f"[green]Indexed {tag}: {st}[/green]")

    return outputs
