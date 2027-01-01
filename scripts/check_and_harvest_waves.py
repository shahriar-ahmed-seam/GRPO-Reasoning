"""Monitor and auto-harvest all active Q1/TMLR Kaggle Dual-T4 GPU waves across accounts."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KDIR = Path.home() / ".kaggle"


def main() -> None:
    waves = [
        {"wave": "wave6_bird500_passk", "ref": "shahriarahmedseam/verisql-wave6-bird500-passk", "token_file": "access_token", "out_dir": "wave6_results"},
        {"wave": "wave7_llama32_crossfamily", "ref": "shahriarahmedseam/verisql-wave7-llama32-crossfamily", "token_file": "access_token", "out_dir": "wave7_results"},
    ]
    active_file = REPO_ROOT / "outputs/active_q1_waves.json"
    if active_file.exists():
        for w in json.loads(active_file.read_text(encoding="utf-8")):
            w["out_dir"] = f"{w['wave'].split('_')[0]}_results"
            waves.append(w)

    for w in waves:
        tok = (KDIR / w["token_file"]).read_text(encoding="utf-8").strip()
        env = {**os.environ, "KAGGLE_API_TOKEN": tok}
        r = subprocess.run(
            ["uv", "run", "kaggle", "kernels", "status", w["ref"]],
            env=env,
            capture_output=True,
            text=True,
        )
        lines = [line for line in (r.stdout + "\n" + r.stderr).splitlines() if "status" in line.lower()]
        status_str = lines[-1] if lines else (r.stdout or r.stderr).strip()
        dest = REPO_ROOT / "outputs" / w["out_dir"]
        harvested = dest.exists() and any(dest.rglob("*.json"))
        print(f"{w['wave']:36s} | {w['ref']:48s} | harvested={str(harvested):5s} | {status_str}")

        if "COMPLETE" in status_str.upper() and not harvested:
            dest.mkdir(parents=True, exist_ok=True)
            print(f"  -> Harvesting completed wave {w['ref']} into {dest} ...")
            subprocess.run(
                ["uv", "run", "kaggle", "kernels", "output", w["ref"], "-p", str(dest)],
                env=env,
                check=False,
            )


if __name__ == "__main__":
    main()
