"""Measure solvers and trace builders on freshly generated puzzles.

This needs no competition data, so anyone can run it. It answers: for puzzles drawn
from our own generators, how often does each solver get the right answer, and how
often does each trace builder conclude with it? Puzzles come from this repo's
generators, so these numbers describe the tooling, not leaderboard performance.

Usage:
    python -m src.pipeline.synthetic_eval --per-difficulty 100 --out reports/synthetic_eval.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from src.pipeline.registry import CATEGORIES, GENERATORS, answers_match, build_trace, detect_category, solve, trace_answer


def evaluate(per_difficulty: int = 50, difficulties=(1, 2, 3), seed: int = 0) -> dict:
    results = {}
    for cat in CATEGORIES:
        gen = GENERATORS[cat]
        rows = []
        for d in difficulties:
            n = routed = solved = traced = trace_ok = 0
            t0 = time.perf_counter()
            for i in range(per_difficulty):
                sample = gen(difficulty=d, seed=seed + 10_000 * d + i)
                prompt, gt = sample["prompt"], str(sample["answer"])
                n += 1
                routed += detect_category(prompt) == cat
                solved += answers_match(gt, solve(prompt, cat)["answer"])
                tr = build_trace(prompt, cat)  # unaided: no label passed in
                traced += tr is not None
                trace_ok += answers_match(gt, trace_answer(tr))
            rows.append({
                "difficulty": d,
                "n": n,
                "routed": routed,
                "solver_correct": solved,
                "trace_built": traced,
                "trace_correct": trace_ok,
                "seconds": round(time.perf_counter() - t0, 2),
            })
        results[cat] = rows
    return {
        "per_difficulty": per_difficulty,
        "seed": seed,
        "python": platform.python_version(),
        "results": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-difficulty", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="reports/synthetic_eval.json")
    args = p.parse_args()

    report = evaluate(args.per_difficulty, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{'category':<18} {'diff':>4} {'n':>5} {'routed':>7} {'solver':>7} {'trace':>7}")
    for cat, rows in report["results"].items():
        for r in rows:
            print(f"{cat:<18} {r['difficulty']:>4} {r['n']:>5} {r['routed']:>7} {r['solver_correct']:>7} {r['trace_correct']:>7}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
