#!/usr/bin/env python3
"""Generate the 18-case SGLang vs Basalt comparison Markdown table from benchmark JSONs.

Usage (from repo root or anywhere):
    python3 -I qwen4-35b-a3b/make_table.py
"""
import json
from pathlib import Path
import sys


def load_cases(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results")
    if not isinstance(results, list):
        raise SystemExit(f"{path.name}: expected 'results' list")
    return data, results


def case_key(row: dict) -> tuple[str, bool, int]:
    return (str(row["kind"]), bool(row["thinking"]), int(row["conc"]))


def build_table(here: Path) -> str:
    sgl_meta, sgl_rows = load_cases(here / "bench-qwen4.json")
    bas_meta, bas_rows = load_cases(here / "bench-basalt.json")

    if len(sgl_rows) != 18 or len(bas_rows) != 18:
        raise SystemExit(
            f"Expected 18 cases in each JSON, got SGLang={len(sgl_rows)} Basalt={len(bas_rows)}"
        )

    sgl_keys = [case_key(r) for r in sgl_rows]
    bas_keys = [case_key(r) for r in bas_rows]
    if sgl_keys != bas_keys:
        raise SystemExit("Case ID mismatch between bench-qwen4.json and bench-basalt.json")

    if sgl_meta.get("max_tokens") != bas_meta.get("max_tokens"):
        raise SystemExit(
            f"max_tokens mismatch: SGLang={sgl_meta.get('max_tokens')} Basalt={bas_meta.get('max_tokens')}"
        )

    lines = [
        "| # | Prompt | Thinking | Conc | SGLang per-req (tok/s) | Basalt per-req (tok/s) | Per-req speedup | SGLang agg (tok/s) | Basalt agg (tok/s) | SGLang TTFT (s) | Basalt TTFT (s) | Reps / OK |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for idx, (s, b) in enumerate(zip(sgl_rows, bas_rows), start=1):
        s_per = float(s["per_req_tps_median"])
        b_per = float(b["per_req_tps_median"])
        speedup = (b_per / s_per) if s_per > 0 else 0.0
        s_agg = float(s["agg_tps_median"])
        b_agg = float(b["agg_tps_median"])
        s_ttft = float(s["ttft_median"])
        b_ttft = float(b["ttft_median"])
        reps_s = int(s["reps"])
        reps_b = int(b["reps"])
        reps_str = str(reps_s) if reps_s == reps_b else f"{reps_s}/{reps_b}"
        ok_str = "pass" if (s.get("ok") and b.get("ok")) else "FAIL"
        thinking_str = "on" if s["thinking"] else "off"

        lines.append(
            f"| {idx} | {s['kind']} | {thinking_str} | {s['conc']} "
            f"| {s_per:.1f} | {b_per:.1f} | {speedup:.2f}× "
            f"| {s_agg:.1f} | {b_agg:.1f} "
            f"| {s_ttft:.2f} | {b_ttft:.2f} "
            f"| {reps_str} / {ok_str} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    here = Path(__file__).resolve().parent
    sys.stdout.write(build_table(here))


if __name__ == "__main__":
    main()
