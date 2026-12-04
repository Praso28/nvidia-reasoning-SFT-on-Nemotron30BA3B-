"""Generator -> parser -> solver -> trace round trips for every category."""
import pytest

from src.pipeline.registry import (
    CATEGORIES,
    GENERATORS,
    answers_match,
    build_trace,
    detect_category,
    solve,
    trace_answer,
)

SEEDS = range(25)
EXACT_CATEGORIES = [c for c in CATEGORIES if c != "equation"]


@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_prompts_route_to_their_category(category, difficulty):
    for seed in SEEDS:
        prompt = GENERATORS[category](difficulty=difficulty, seed=seed)["prompt"]
        assert detect_category(prompt) == category


@pytest.mark.parametrize("category", EXACT_CATEGORIES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_solver_and_trace_are_correct(category, difficulty):
    for seed in SEEDS:
        sample = GENERATORS[category](difficulty=difficulty, seed=seed)
        assert answers_match(sample["answer"], solve(sample["prompt"], category)["answer"]), sample["prompt"]
        trace = build_trace(sample["prompt"], category)
        assert answers_match(sample["answer"], trace_answer(trace)), sample["prompt"]


@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_equation_with_label_always_traces_correctly(difficulty):
    """With the label available to break rule ties, every generated equation trace is right."""
    for seed in SEEDS:
        sample = GENERATORS["equation"](difficulty=difficulty, seed=seed)
        trace = build_trace(sample["prompt"], "equation", gt_answer=sample["answer"])
        assert answers_match(sample["answer"], trace_answer(trace)), sample["prompt"]


def test_equation_solver_accuracy_floor():
    """Unaided, the equation solver is not perfect on generated data (see docs/RESULTS.md).
    Guard against regressions below the level measured when this test was written."""
    hits = total = 0
    for difficulty in (1, 2, 3):
        for seed in range(100):
            sample = GENERATORS["equation"](difficulty=difficulty, seed=seed)
            total += 1
            hits += answers_match(sample["answer"], solve(sample["prompt"], "equation")["answer"])
    assert hits / total >= 0.85


@pytest.mark.xfail(strict=True, reason="known: '-' prefixed negatives are re-written with the operator symbol")
def test_equation_keeps_plain_minus_sign():
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n19\\70 = -51\n22\\43 = -21\n50\\37 = 13\n57\\24 = 33\n"
        "Now, determine the result for: 28\\69"
    )
    assert solve(prompt, "equation")["answer"] == "-41"


def test_unknown_prompt():
    assert detect_category("What is the capital of France?") == "unknown"
    assert solve("What is the capital of France?")["answer"] == ""
    assert build_trace("What is the capital of France?") is None


@pytest.mark.parametrize(
    "trace, expected",
    [
        ("step\nTherefore the answer is 42.", "42"),
        ("step\nTherefore the answer is 3.14", "3.14"),
        ("step\nTherefore, the final result is XIV.", "XIV"),
        ("no conclusion here", None),
        (None, None),
    ],
)
def test_trace_answer(trace, expected):
    assert trace_answer(trace) == expected
