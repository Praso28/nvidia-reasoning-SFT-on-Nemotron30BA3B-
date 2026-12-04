import json

from src.pipeline.build_sft_dataset import build, format_completion, process_row
from src.pipeline.registry import CATEGORIES, GENERATORS


def _rows(n_per_cat=5):
    rows = []
    for cat in CATEGORIES:
        for i in range(n_per_cat):
            s = GENERATORS[cat](difficulty=2, seed=i)
            rows.append({"id": f"{cat}-{i}", "prompt": s["prompt"], "answer": s["answer"]})
    return rows


def test_build_keeps_verified_rows_and_reports_every_category():
    rows = _rows()
    kept, summary = build(rows)
    assert summary["rows"] == len(rows)
    assert summary["kept"] == len(kept) == len(rows)  # labels let equation traces break ties
    assert set(summary["per_category"]) == set(CATEGORIES)
    for rec in kept:
        assert rec["completion"].startswith("<think>\n")
        assert rec["completion"].endswith(f"\\boxed{{{rec['ground_truth']}}}")
        json.dumps(rec)


def test_build_is_deterministic():
    rows = _rows(3)
    a, _ = build(rows, seed=7)
    b, _ = build(rows, seed=7)
    assert [r["id"] for r in a] == [r["id"] for r in b]


def test_wrong_label_is_rejected():
    s = GENERATORS["numeral"](difficulty=1, seed=0)
    cat, status, rec = process_row(("x", s["prompt"], "NOT-THE-ANSWER", True, 7680))
    assert (cat, status, rec) == ("numeral", "wrong_answer", None)


def test_token_budget_is_enforced():
    s = GENERATORS["bit_manipulation"](difficulty=3, seed=0)
    _, status, _ = process_row(("x", s["prompt"], s["answer"], True, 50))
    assert status == "too_long"


def test_unknown_category_is_rejected():
    _, status, _ = process_row(("x", "hello", "1", True, 7680))
    assert status == "unknown_category"


def test_format_completion():
    assert format_completion("  a\nb  ", "7") == "<think>\na\nb\n</think>\n\\boxed{7}"
