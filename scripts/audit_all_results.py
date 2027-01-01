"""Comprehensive forensic summary across all completed VeriSQL-3B Kaggle waves."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    wave_dirs = sorted(p for p in (REPO_ROOT / "outputs").glob("wave*_results") if p.is_dir())
    for wd in wave_dirs:
        eval_jsons = [
            jf
            for jf in sorted(wd.rglob("*.json"))
            if "eval" in str(jf.parent)
            and "manifest" not in jf.name
            and "trainer_state" not in jf.name
            and "config" not in jf.name
        ]
        if not eval_jsons:
            continue
        print(f"\n==================== {wd.name} ({len(eval_jsons)} eval reports) ====================")
        for jf in eval_jsons:
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                if "metrics" not in d:
                    continue
                m = d["metrics"]
                n = d.get("num_examples", len(d.get("samples", [])))
                ex = m.get("ex_at_1", 0.0) * 100.0
                sex = m.get("bird_set_ex_at_1", m.get("ex_at_1", 0.0)) * 100.0
                val = m.get("valid_sql_rate", 0.0) * 100.0
                fmt = m.get("strict_format_rate", 0.0) * 100.0
                lat = m.get("median_latency_ms", "-")
                tok = m.get("mean_output_tokens", "-")
                tps = m.get("tokens_per_sec", "-")
                pk = m.get("pass_at_k", {})
                maj = m.get("bird_set_maj_at_8", m.get("maj_at_8"))
                extra = ""
                if len(pk) > 1:
                    pk_fmt = ", ".join(f"{k}={v * 100:.1f}%" for k, v in pk.items())
                    extra += f" | {pk_fmt}"
                if maj is not None:
                    extra += f" | Maj@8={maj * 100:.1f}%"
                print(
                    f"  {jf.name:54s} | n={n:4d} | EX={ex:5.2f}% | SetEX={sex:5.2f}% "
                    f"| Val={val:5.1f}% | Fmt={fmt:5.1f}% | Lat={str(lat):>6s}ms | Tok={str(tok):>5s} ({tps}t/s){extra}"
                )
            except Exception as exc:
                print(f"  ERR {jf.name}: {exc}")


if __name__ == "__main__":
    main()
