"""
Full Dataset Audit — v8 Coverage, Token Limits, Class Balance, Answer Correctness.

Checks per category:
  1. Entry count and class balance
  2. Token length distribution (against 7680 eval hard limit)
  3. Wrong-answer entries (\boxed{pred} != ground_truth)
  4. Missing \boxed{} in completions
  5. Phantom \boxed{-} inside <think> blocks
  6. Produces clean v9 dataset (wrong/broken entries removed, reshuffled)

Usage:
  cd f:/D_backup/Work/Nemotron/project
  python scratch_full_audit.py          # uses fast char estimator
  python scratch_full_audit.py --exact  # uses exact tokenizer (slow, needs sentencepiece)
"""
from __future__ import annotations

import json
import re
import sys
import time
import argparse
from collections import defaultdict
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.resolve()))

TOKENIZER_PATH  = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
V8_PATH         = Path("f:/D_backup/Work/Nemotron/project/training/sft_dataset_v8.jsonl")
V9_PATH         = Path("f:/D_backup/Work/Nemotron/project/training/sft_dataset_v9.jsonl")

# Competition hard limits
EVAL_MAX_TOKENS  = 7680   # completion cut-off in evaluator (temperature=0.0)
TRAIN_MAX_TOTAL  = 7682   # what kagglerun.py skips at (prompt_toks + comp_toks)
CHARS_PER_TOKEN  = 3.8    # Nemotron BPE empirical estimate (conservative — tends to overcount)

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

# ── argument parsing ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--exact", action="store_true", help="Use exact tokenizer (requires sentencepiece)")
args = parser.parse_args()

# ── tokenizer setup ────────────────────────────────────────────────────────────
USE_EXACT = False

if args.exact:
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        test_ids = tok.encode("hello world test", add_special_tokens=False).ids
        USE_EXACT = True
        print(f"[OK] Exact tokenizer loaded from {TOKENIZER_PATH}")
    except Exception as e:
        print(f"[WARN] Exact tokenizer failed ({e}) — falling back to char estimator")

if not USE_EXACT:
    print(f"[INFO] Using character-based token estimator ({CHARS_PER_TOKEN} chars/token)")
    print(f"[INFO] Run with --exact for precise counts (requires tokenizers library to work)")

def token_len_estimate(text: str) -> int:
    """Estimate token count from character count."""
    return int(len(text) / CHARS_PER_TOKEN) + 1

def token_len_exact(text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)

token_len = token_len_exact if USE_EXACT else token_len_estimate

# ── helpers ────────────────────────────────────────────────────────────────────
MARKER = r'\boxed{'

def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} in text.

    IMPORTANT: Cryptarithm answers can contain '}' (e.g. '"}< ').  The naive
    regex r'[^}]*' stops at the first '}' and gives a FALSE truncation.

    Correct approach: since \\boxed{ans} is ALWAYS the very last token before
    <|im_end|>, the final '}' in the stripped completion closes the boxed, no
    matter what characters appear inside ans.
    """
    # Strip optional trailing <|im_end|> and whitespace
    clean = text.strip()
    if clean.endswith('<|im_end|>'):
        clean = clean[: -len('<|im_end|>')].strip()

    # Find the last \\boxed{
    idx = clean.rfind(MARKER)
    if idx == -1:
        return None

    content = clean[idx + len(MARKER):]   # everything after \boxed{
    if not content.endswith('}'):
        # Malformed — no closing brace at all
        return None

    # Remove the single closing brace (the one that terminates \boxed{...})
    return content[:-1].strip()

def has_phantom_boxed(completion: str) -> bool:
    """Check for \\boxed{–} or \\boxed{-} inside <think> blocks."""
    if "<think>" in completion and "</think>" in completion:
        think_start = completion.index("<think>")
        think_end   = completion.index("</think>")
        think_body  = completion[think_start + 7 : think_end]
        return "\\boxed{–}" in think_body or "\\boxed{-}" in think_body
    return False

def completion_has_think_block(completion: str) -> bool:
    return "<think>" in completion and "</think>" in completion

def get_category(entry: dict) -> str:
    return entry.get("category", "unknown") or "unknown"

# ── load dataset ───────────────────────────────────────────────────────────────
print(f"\nLoading {V8_PATH}...")
t0 = time.time()
with open(V8_PATH, "r", encoding="utf-8") as f:
    entries = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(entries):,} entries in {time.time()-t0:.1f}s\n")

# ── per-entry analysis ─────────────────────────────────────────────────────────
cat_total          : dict[str, int]       = defaultdict(int)
cat_wrong_ans      : dict[str, list]      = defaultdict(list)
cat_no_boxed       : dict[str, list]      = defaultdict(list)
cat_phantom        : dict[str, list]      = defaultdict(list)
cat_over_eval      : dict[str, list]      = defaultdict(list)
cat_over_train     : dict[str, list]      = defaultdict(list)
cat_comp_lens      : dict[str, list]      = defaultdict(list)
cat_total_lens     : dict[str, list]      = defaultdict(list)
cat_no_think       : dict[str, list]      = defaultdict(list)

keep_entries   : list = []
drop_wrong     = 0
drop_no_boxed  = 0
drop_phantom   = 0
drop_over_eval = 0

print(f"Auditing {len(entries):,} entries...")
t0 = time.time()

for i, e in enumerate(entries):
    if i % 3000 == 0 and i > 0:
        elapsed = time.time() - t0
        eta = elapsed / i * (len(entries) - i)
        print(f"  [{i:>6}/{len(entries)}] {elapsed:.0f}s elapsed, {eta:.0f}s remaining", flush=True)

    cat        = get_category(e)
    eid        = e.get("id", f"idx_{i}")
    prompt     = e.get("prompt", "")
    completion = e.get("completion", "")
    gt         = str(e.get("ground_truth", "")).strip()
    is_core    = eid.startswith("real_") or "add_" in eid

    cat_total[cat] += 1

    # ── 1. build full strings for token counting ───────────────────────────────
    prompt_str = (
        f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )
    comp_str = completion if completion.endswith("<|im_end|>") else completion + "<|im_end|>"

    prompt_toks = token_len(prompt_str)
    comp_toks   = token_len(comp_str)
    total_toks  = prompt_toks + comp_toks

    cat_comp_lens[cat].append(comp_toks)
    cat_total_lens[cat].append(total_toks)

    over_eval  = comp_toks  > EVAL_MAX_TOKENS
    over_train = total_toks > TRAIN_MAX_TOTAL

    if over_eval:
        cat_over_eval[cat].append((eid, comp_toks))
    if over_train:
        cat_over_train[cat].append((eid, total_toks))

    # ── 2. structural checks ───────────────────────────────────────────────────
    pred    = extract_last_boxed(completion)
    no_box  = pred is None
    wrong   = bool(gt) and pred is not None and pred.lower() != gt.lower()
    phantom = has_phantom_boxed(completion)
    no_think = is_core and not completion_has_think_block(completion)

    if no_box and is_core:
        cat_no_boxed[cat].append(eid)
    if wrong:
        cat_wrong_ans[cat].append((eid, gt, pred))
    if phantom:
        cat_phantom[cat].append(eid)
    if no_think:
        cat_no_think[cat].append(eid)

    # ── 3. keep/drop decision ──────────────────────────────────────────────────
    drop = False

    if over_eval:
        drop_over_eval += 1
        drop = True
    if no_box and bool(gt):   # no boxed AND has ground truth → wrong entry
        drop_no_boxed += 1
        drop = True
    if wrong:
        drop_wrong += 1
        drop = True
    if phantom:
        drop_phantom += 1
        drop = True

    if not drop:
        keep_entries.append(e)

total_dropped = len(entries) - len(keep_entries)

# ── output ─────────────────────────────────────────────────────────────────────
BAR = "=" * 76
SEP = "-" * 76

print(f"\n{BAR}")
mode_tag = "EXACT TOKENIZER" if USE_EXACT else f"CHAR ESTIMATOR ({CHARS_PER_TOKEN} ch/tok)"
print(f"  NEMOTRON SFT v8 DATASET AUDIT  [{mode_tag}]")
print(f"  {V8_PATH.name}  |  {len(entries):,} entries")
print(BAR)

# ── category counts & quality issues ──────────────────────────────────────────
print(f"\n{'Category':<24} {'Count':>6} {'%Total':>7} {'WrongAns':>9} {'NoBox':>6} {'Phantom':>8} {'>7680tok':>9}")
print(SEP)

all_cats = sorted(cat_total.keys())
total_n = sum(cat_total.values())

for cat in all_cats:
    n      = cat_total[cat]
    pct    = 100.0 * n / total_n
    wrong  = len(cat_wrong_ans[cat])
    nobox  = len(cat_no_boxed[cat])
    phant  = len(cat_phantom[cat])
    oeval  = len(cat_over_eval[cat])
    print(f"  {cat:<22} {n:>6} {pct:>7.1f}% {wrong:>9} {nobox:>6} {phant:>8} {oeval:>9}")

print(SEP)
print(f"  {'TOTAL':<22} {total_n:>6} {'100.0%':>8} "
      f"{sum(len(v) for v in cat_wrong_ans.values()):>9} "
      f"{sum(len(v) for v in cat_no_boxed.values()):>6} "
      f"{sum(len(v) for v in cat_phantom.values()):>8} "
      f"{sum(len(v) for v in cat_over_eval.values()):>9}")

# ── token length distribution ─────────────────────────────────────────────────
print(f"\n{BAR}")
print(f"  COMPLETION TOKEN LENGTH DISTRIBUTION  (eval cut-off = {EVAL_MAX_TOKENS})")
print(BAR)
print(f"{'Category':<24} {'Count':>5} {'Min':>5} {'P50':>6} {'P90':>6} {'P99':>6} {'Max':>6} {'%>7680':>8}")
print(SEP)

for cat in all_cats:
    lens = sorted(cat_comp_lens[cat])
    if not lens:
        continue
    n   = len(lens)
    mn  = lens[0]
    p50 = lens[n // 2]
    p90 = lens[int(n * 0.90)]
    p99 = lens[int(n * 0.99)]
    mx  = lens[-1]
    pct_ov = 100.0 * sum(1 for l in lens if l > EVAL_MAX_TOKENS) / n
    flag = " ⚠" if pct_ov > 0 else ""
    print(f"  {cat:<22} {n:>5} {mn:>5} {p50:>6} {p90:>6} {p99:>6} {mx:>6} {pct_ov:>7.1f}%{flag}")

# ── class balance before/after ────────────────────────────────────────────────
print(f"\n{BAR}")
print(f"  CLASS BALANCE: v8  →  v9 (after cleaning)")
print(BAR)
print(f"{'Category':<24} {'v8 Count':>9} {'v9 Count':>9} {'Dropped':>8} {'Drop%':>7} {'Balance%':>9}")
print(SEP)

cat_after: dict[str, int] = defaultdict(int)
for e in keep_entries:
    cat_after[get_category(e)] += 1

kept_total = len(keep_entries)
for cat in all_cats:
    bef  = cat_total[cat]
    aft  = cat_after.get(cat, 0)
    drp  = bef - aft
    dpct = 100.0 * drp / bef if bef else 0.0
    bal  = 100.0 * aft / kept_total if kept_total else 0.0
    flag = ""
    # Flag severely imbalanced: if one core category has < 3% of total
    if cat not in ("matching", "spelling", "concatenation", "lstrip", "splitting") and bal < 3.0:
        flag = " ⚠ UNDERREPRESENTED"
    print(f"  {cat:<22} {bef:>9} {aft:>9} {drp:>8} {dpct:>6.1f}% {bal:>8.1f}%{flag}")

print(SEP)
print(f"  {'TOTAL':<22} {total_n:>9} {kept_total:>9} {total_dropped:>8} {100.0*total_dropped/total_n:>6.1f}%")

# ── drop breakdown ────────────────────────────────────────────────────────────
print(f"\n{BAR}")
print(f"  DROP BREAKDOWN")
print(BAR)
print(f"  Wrong answer (\\boxed{{pred}} != ground_truth)       : {drop_wrong:>6}")
print(f"  No \\boxed{{}} in core entry completion              : {drop_no_boxed:>6}")
print(f"  Phantom \\boxed{{–}} inside <think> block            : {drop_phantom:>6}")
print(f"  Completion > {EVAL_MAX_TOKENS} tokens (eval cut-off)           : {drop_over_eval:>6}")
print(f"  ─────────────────────────────────────────────────────")
print(f"  TOTAL dropped                                      : {total_dropped:>6}")
print(f"  TOTAL kept  → sft_dataset_v9.jsonl                 : {kept_total:>6}")

# ── wrong answer samples ──────────────────────────────────────────────────────
print(f"\n{BAR}")
print(f"  SAMPLE WRONG-ANSWER ENTRIES (up to 5 per category)")
print(BAR)
any_wrong = False
for cat in all_cats:
    samples = cat_wrong_ans[cat][:5]
    if samples:
        any_wrong = True
        print(f"\n  [{cat}] — {len(cat_wrong_ans[cat])} wrong entries")
        for eid, gt, pred in samples:
            print(f"    {eid[:16]:<18}  gt={repr(gt):<20}  pred={repr(pred)}")
if not any_wrong:
    print("  None found — dataset is clean!")

# ── over-limit samples ────────────────────────────────────────────────────────
any_over = sum(len(v) for v in cat_over_eval.values())
if any_over:
    print(f"\n{BAR}")
    print(f"  ENTRIES EXCEEDING {EVAL_MAX_TOKENS}-TOKEN EVAL LIMIT")
    print(BAR)
    for cat in all_cats:
        samples = cat_over_eval[cat][:3]
        if samples:
            print(f"\n  [{cat}] — {len(cat_over_eval[cat])} entries")
            for eid, toks in samples:
                print(f"    {eid[:20]}  comp_tokens={toks}")

# ── write v9 ─────────────────────────────────────────────────────────────────
import random
print(f"\n{BAR}")
print(f"  WRITING v9 → {V9_PATH}")
print(BAR)

random.seed(42)
random.shuffle(keep_entries)
V9_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(V9_PATH, "w", encoding="utf-8") as f:
    for e in keep_entries:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

size_mb = V9_PATH.stat().st_size / 1e6
print(f"  Written {kept_total:,} entries ({size_mb:.1f} MB) to {V9_PATH}")
print(f"\nTotal audit time: {time.time()-t0:.1f}s")
print(BAR)
print()

# ── quick recommendation ──────────────────────────────────────────────────────
print("  RECOMMENDATIONS:")
for cat in all_cats:
    bal = 100.0 * cat_after.get(cat, 0) / kept_total if kept_total else 0.0
    core_cats = {"gravity","unit_conversion","numeral","cipher","cryptarithm","equation","bit_manipulation"}
    if cat in core_cats and bal < 3.0:
        print(f"  ⚠  [{cat}] only {cat_after.get(cat,0)} entries ({bal:.1f}%) — needs more training data!")
    elif cat in core_cats and len(cat_wrong_ans[cat]) / max(cat_total[cat], 1) > 0.05:
        pct = 100.0 * len(cat_wrong_ans[cat]) / cat_total[cat]
        print(f"  ⚠  [{cat}] {pct:.1f}% wrong-answer contamination — trace generator may have bugs!")
print(BAR)
