"""Fast parallel status checker for all active VeriSQL-3B Kaggle Dual-T4 waves across accounts."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KDIR = Path.home() / ".kaggle"


def _check_one(w: dict[str, str]) -> tuple[str, str, str]:
    tok = (KDIR / w["token_file"]).read_text(encoding="utf-8").strip()
    env = {**os.environ, "KAGGLE_API_TOKEN": tok}
    r = subprocess.run(
        ["uv", "run", "kaggle", "kernels", "status", w["ref"]],
        env=env,
        capture_output=True,
        text=True,
    )
    lines = [line for line in (r.stdout + "\n" + r.stderr).splitlines() if "status" in line.lower()]
    st = lines[-1].split("status")[-1].strip().strip('"').replace("KernelWorkerStatus.", "") if lines else "UNKNOWN"
    return w["wave"], w["ref"], st


def main() -> None:
    waves = [
        {"wave": "wave6_bird500_passk", "ref": "shahriarahmedseam/verisql-wave6-bird500-passk", "token_file": "access_token"},
        {"wave": "wave7_llama32_crossfamily", "ref": "shahriarahmedseam/verisql-wave7-llama32-crossfamily", "token_file": "access_token"},
    ]
    active_file = REPO_ROOT / "outputs/active_q1_waves.json"
    if active_file.exists():
        waves.extend(json.loads(active_file.read_text(encoding="utf-8")))

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(waves)) as pool:
        rows = list(pool.map(_check_one, waves))

    counts = {"COMPLETE": 0, "RUNNING": 0, "ERROR": 0, "OTHER": 0}
    print(f"{'WAVE':36s} | {'KAGGLE KERNEL':50s} | STATUS")
    print("-" * 102)
    for wave, ref, st in rows:
        u = st.upper()
        if "COMPLETE" in u:
            counts["COMPLETE"] += 1
        elif "RUNNING" in u or "QUEUED" in u:
            counts["RUNNING"] += 1
        elif "ERROR" in u or "CANCEL" in u:
            counts["ERROR"] += 1
        else:
            counts["OTHER"] += 1
        print(f"{wave:36s} | {ref:50s} | {st}")
    print("-" * 102)
    print(
        f"COMPLETE: {counts['COMPLETE']}  |  RUNNING: {counts['RUNNING']}  |  "
        f"ERROR: {counts['ERROR']}  |  OTHER: {counts['OTHER']}  (Total: {len(rows)})"
    )


if __name__ == "__main__":
    main()
