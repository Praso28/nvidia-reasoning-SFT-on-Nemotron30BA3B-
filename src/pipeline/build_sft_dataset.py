"""Build a verified SFT dataset from the competition's train.csv.

For every row: detect the category, build a reasoning trace with the category's
programmatic builder, and keep the row only if

  1. a trace was produced,
  2. the answer the trace concludes with matches the label (same tolerance as the
     benchmark: exact for strings, 1% relative for numbers), and
  3. prompt + completion fit the token budget (approximated as chars / 3 unless a
     tokenizer is given).

Kept rows are written as JSONL in the chat format the Kaggle training notebook
expects. A JSON summary with per-category counts and rejection reasons is written
next to it, so every dataset version can be compared to the last.

Usage:
    python -m src.pipeline.build_sft_dataset --data-path train.csv --out training/sft_dataset.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.pipeline.registry import answers_match, build_trace, detect_category, trace_answer

PROMPT_SUFFIX = "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
DEFAULT_MAX_TOKENS = 7680


def format_completion(trace: str, answer: str) -> str:
    """Wrap a trace in the think/answer layout used for training."""
    return f"<think>\n{trace.strip()}\n</think>\n\\boxed{{{answer}}}"


def approx_tokens(prompt: str, completion: str, tokenizer=None) -> int:
    text = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n{completion}<|im_end|>"
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return int(len(text) / 3.0)


def process_row(args: Tuple[str, str, str, bool, int]) -> Tuple[str, str, Optional[Dict]]:
    """Return (category, status, record-or-None). status is 'kept' or a rejection reason."""
    row_id, prompt, answer, use_label, max_tokens = args
    category = detect_category(prompt)
    if category == "unknown":
        return category, "unknown_category", None
    try:
        trace = build_trace(prompt, category, gt_answer=answer if use_label else None)
    except Exception as exc:
        return category, f"builder_error:{type(exc).__name__}", None
    if not trace:
        return category, "no_trace", None
    concluded = trace_answer(trace)
    if concluded is None:
        return category, "no_final_answer", None
    if not answers_match(answer, concluded):
        return category, "wrong_answer", None
    completion = format_completion(trace, answer)
    n_tokens = approx_tokens(prompt, completion)
    if n_tokens > max_tokens:
        return category, "too_long", None
    return category, "kept", {
        "id": row_id,
        "category": category,
        "prompt": prompt,
        "completion": completion,
        "ground_truth": answer,
        "approx_tokens": n_tokens,
    }


def build(rows, *, use_label: bool = True, max_tokens: int = DEFAULT_MAX_TOKENS, workers: int = 1, seed: int = 42):
    jobs = [(str(r["id"]), str(r["prompt"]), str(r["answer"]).strip(), use_label, max_tokens) for r in rows]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(process_row, jobs, chunksize=16))
    else:
        results = [process_row(j) for j in jobs]

    kept = [rec for _, status, rec in results if status == "kept"]
    per_cat: Dict[str, Counter] = defaultdict(Counter)
    for category, status, _ in results:
        per_cat[category]["total"] += 1
        per_cat[category][status] += 1

    random.Random(seed).shuffle(kept)
    summary = {
        "rows": len(jobs),
        "kept": len(kept),
        "use_label_for_ambiguous_rules": use_label,
        "max_tokens": max_tokens,
        "per_category": {c: dict(sorted(cnt.items())) for c, cnt in sorted(per_cat.items())},
    }
    return kept, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", required=True, help="CSV with id, prompt, answer columns (the competition train.csv)")
    p.add_argument("--out", default="training/sft_dataset.jsonl")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--no-label", action="store_true", help="don't let builders use the label to break rule ties")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import pandas as pd

    rows = pd.read_csv(args.data_path).to_dict("records")
    kept, summary = build(
        rows, use_label=not args.no_label, max_tokens=args.max_tokens, workers=args.workers, seed=args.seed
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Kept {summary['kept']}/{summary['rows']} rows -> {out}")
    for cat, cnt in summary["per_category"].items():
        print(f"  {cat:<18} kept {cnt.get('kept', 0):>5} / {cnt['total']:<5} {cnt}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
