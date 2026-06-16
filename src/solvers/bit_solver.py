"""Bit manipulation solver using linear stride search and bit columns."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver

N_BITS = 8
SYM_FAMILIES = ("XOR", "OR", "AND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
DEFAULT_FAMILY = "DEFAULT"
SECTION_ORDER = (
    "Identity",
    "NOT",
    "Constant",
    "AND",
    "OR",
    "XOR",
    "AND-NOT",
    "OR-NOT",
    "XOR-NOT",
)

# Map section names to their constituent family codes.
_SECTION_TO_FAMILIES = {
    "Identity": ("I",),
    "NOT": ("NOT",),
    "Constant": ("0", "1"),
}

# Reverse map: family code -> section name.
_FAMILY_TO_SECTION: dict[str, str] = {}
for _section in SECTION_ORDER:
    for _fam in _SECTION_TO_FAMILIES.get(_section, (_section,)):
        _FAMILY_TO_SECTION[_fam] = _section


@dataclass(frozen=True)
class RuleCandidate:
    family: str
    primary: Optional[int]
    secondary: Optional[int]
    expr: str

    @property
    def is_default(self) -> bool:
        return self.family == DEFAULT_FAMILY


def _normalize_bits(value: str) -> str:
    return "".join(ch for ch in str(value) if ch in {"0", "1"})


def _column_bits(values: Sequence[str], bit: int) -> str:
    return "".join(v[bit] for v in values)


def _bit_not(bit: str) -> str:
    return "1" if bit == "0" else "0"


def _invert(bits: str) -> str:
    return "".join(_bit_not(b) for b in bits)


def _column_hash(bits: str, total_examples: int) -> str:
    ones = bits.count("1")
    if ones == 0 or ones == total_examples:
        return "a"
    return format(ones, "x")


def _evaluate_binary(a: str, b: str, family: str) -> str:
    if family in ("AND", "AND-NOT"):
        return "1" if a == "1" and b == "1" else "0"
    if family in ("OR", "OR-NOT"):
        return "1" if a == "1" or b == "1" else "0"
    if family in ("XOR", "XOR-NOT"):
        return "1" if a != b else "0"
    raise ValueError(f"Unsupported family {family}")


def _apply_family(
    a_bits: str, b_bits: str, family: str, invert_second: bool = False
) -> str:
    b_eff = _invert(b_bits) if invert_second else b_bits
    out = []
    for x, y in zip(a_bits, b_eff):
        out.append(_evaluate_binary(x, y, family))
    return "".join(out)


def _find_match(
    candidates: List[RuleCandidate], fam: str, ep: Optional[int], es: Optional[int]
) -> Optional[RuleCandidate]:
    for c in candidates:
        if c.family != fam:
            continue
        if c.primary == ep and (fam not in PAIR_FAMILIES or c.secondary == es):
            return c
    return None


def _find_all_left_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[List[RuleCandidate]]:
    if not all_matches or not all_matches[0]:
        return []
    runs = []
    for start_cand in all_matches[0]:
        fam = start_cand.family
        strides = [(1, 1)]
        for p_step, s_step in strides:
            chain = [start_cand]
            cur_p = start_cand.primary
            cur_s = start_cand.secondary
            for b in range(1, len(all_matches)):
                ep = (cur_p + p_step) % N_BITS if cur_p is not None else None
                es = (cur_s + s_step) % N_BITS if cur_s is not None else None
                found = _find_match(all_matches[b], fam, ep, es)
                if found is None:
                    break
                chain.append(found)
                cur_p, cur_s = ep, es
            runs.append(chain)
    return runs


def _find_all_right_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[List[RuleCandidate]]:
    n = len(all_matches)
    if not all_matches or not all_matches[-1]:
        return []
    runs = []
    for end_cand in all_matches[-1]:
        fam = end_cand.family
        strides = [(1, 1)]
        for p_step, s_step in strides:
            chain = [end_cand]
            cur_p = end_cand.primary
            cur_s = end_cand.secondary
            for k in range(1, n):
                b = n - 1 - k
                pp = (cur_p - p_step) % N_BITS if cur_p is not None else None
                ps = (cur_s - s_step) % N_BITS if cur_s is not None else None
                found = _find_match(all_matches[b], fam, pp, ps)
                if found is None:
                    break
                chain.insert(0, found)
                cur_p, cur_s = pp, ps
            runs.append(chain)
    return runs


def _extrap_from(
    run: List[RuleCandidate],
    bit: int,
    run_start_bit: int,
    side: str = "left",
) -> Optional[str]:
    if not run:
        return None
    r = run[0]
    p = r.primary
    s = r.secondary
    if p is not None:
        p_off = (p - run_start_bit) % N_BITS
        ep = (p_off + bit) % N_BITS
    else:
        ep = None
    if s is not None:
        s_off = (s - run_start_bit) % N_BITS
        es = (s_off + bit) % N_BITS
    else:
        es = None
    if ep is not None and es is not None:
        return f"?{ep}{es}"
    if ep is not None:
        if side == "left":
            return f"?{ep}?"
        else:
            return f"??{ep}"
    return None


def _evaluate_rule(bits: str, rule: RuleCandidate) -> str:
    if rule.family == "DEFAULT":
        return "1"
    if rule.family == "0":
        return "0"
    if rule.family == "1":
        return "1"
    if rule.family == "I":
        assert rule.primary is not None
        return bits[rule.primary]
    if rule.family == "NOT":
        assert rule.primary is not None
        return _bit_not(bits[rule.primary])
    if rule.family in PAIR_FAMILIES:
        assert rule.primary is not None and rule.secondary is not None
        a = bits[rule.primary]
        b = bits[rule.secondary]
        if "-NOT" in rule.family:
            b = _bit_not(b)
        return _evaluate_binary(a, b, rule.family)
    raise ValueError(f"Unknown family {rule.family}")


class BitSolver(BaseSolver):
    def solve(self, prompt: str) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        examples = parsed["examples"]
        question = parsed["question"]

        if not examples or not question:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": "Missing examples or question"}
            }

        try:
            outputs = [_normalize_bits(ex["output_value"]) for ex in examples]
            inputs = [_normalize_bits(ex["input_value"]) for ex in examples]
            question_bits = _normalize_bits(question)

            if len(outputs[0]) != N_BITS or len(inputs[0]) != N_BITS or len(question_bits) != N_BITS:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "Invalid bit length"}
                }

            n_examples = len(outputs)
            output_columns = [_column_bits(outputs, i) for i in range(N_BITS)]
            input_columns = [_column_bits(inputs, i) for i in range(N_BITS)]
            input_inverted = [_invert(col) for col in input_columns]

            all_matches = {name: [[] for _ in range(N_BITS)] for name in SECTION_ORDER}

            # Unary / Constant matches
            for out_idx, out_col in enumerate(output_columns):
                for i_col, in_col in enumerate(input_columns):
                    if in_col == out_col:
                        all_matches["Identity"][out_idx].append(RuleCandidate("I", i_col, None, f"I{i_col}"))
                    if input_inverted[i_col] == out_col:
                        all_matches["NOT"][out_idx].append(RuleCandidate("NOT", i_col, None, f"NOT{i_col}"))
                if out_col.count("1") == 0:
                    all_matches["Constant"][out_idx].append(RuleCandidate("0", None, None, "C0"))
                if out_col.count("1") == n_examples:
                    all_matches["Constant"][out_idx].append(RuleCandidate("1", None, None, "C1"))

            # Symmetric binary matches
            for fam in SYM_FAMILIES:
                for circ_diff in range(1, N_BITS // 2 + 1):
                    n_pairs = N_BITS // 2 if circ_diff == N_BITS // 2 else N_BITS
                    for a in range(n_pairs):
                        b = (a + circ_diff) % N_BITS
                        col = _apply_family(input_columns[a], input_columns[b], fam)
                        matches = [i for i, out_col in enumerate(output_columns) if col == out_col]
                        for out_idx in matches:
                            all_matches[fam][out_idx].append(RuleCandidate(fam, a, b, f"{fam}{a}{b}"))
                            all_matches[fam][out_idx].append(RuleCandidate(fam, b, a, f"{fam}{b}{a}"))

            # Asymmetric binary matches
            for fam in ASYM_FAMILIES:
                for diff in range(1, N_BITS):
                    for a in range(N_BITS):
                        b = (a + diff) % N_BITS
                        col = _apply_family(input_columns[a], input_columns[b], fam, invert_second=True)
                        matches = [i for i, out_col in enumerate(output_columns) if col == out_col]
                        for out_idx in matches:
                            all_matches[fam][out_idx].append(RuleCandidate(fam, a, b, f"{fam}{a}{b}"))

            # Stride runs per section
            section_lefts = {}
            section_rights = {}
            for name in SECTION_ORDER:
                per_bit = all_matches[name]
                left_runs = _find_all_left_runs(per_bit)
                right_runs = _find_all_right_runs(per_bit)
                section_lefts[name] = max(left_runs, key=len) if left_runs else []
                section_rights[name] = max(right_runs, key=len) if right_runs else []

            # Pick winner family for left and right
            left_winner_name = None
            left_winner_count = 0
            for name in SECTION_ORDER:
                count = len(section_lefts[name])
                if count > left_winner_count:
                    left_winner_count = count
                    left_winner_name = name

            right_winner_name = None
            right_winner_count = 0
            for name in SECTION_ORDER:
                count = len(section_rights[name])
                if count > right_winner_count:
                    right_winner_count = count
                    right_winner_name = name

            left_run = section_lefts[left_winner_name] if left_winner_name else []
            right_run = section_rights[right_winner_name] if right_winner_name else []

            # Truncate overlapping
            left_len_final = left_winner_count
            right_len_final = right_winner_count
            if left_len_final + right_len_final > N_BITS:
                if right_len_final > left_len_final:
                    left_len_final = N_BITS - right_len_final
                    left_run = left_run[:left_len_final]
                else:
                    right_len_final = N_BITS - left_len_final
                    right_run = right_run[-right_len_final:] if right_len_final else []

            right_start_final = N_BITS - right_len_final

            left_fam = left_run[0].family if left_run else None
            right_fam = right_run[0].family if right_run else None
            left_is_binary = left_fam in PAIR_FAMILIES if left_fam else False
            right_is_binary = right_fam in PAIR_FAMILIES if right_fam else False
            left_is_unary = left_fam in UNARY_FAMILIES if left_fam else False
            right_is_unary = right_fam in UNARY_FAMILIES if right_fam else False

            # Extrapolate to preferred expressions
            preferred = []
            if right_winner_count > left_winner_count:
                # Right is longer
                for i in range(N_BITS):
                    if i >= right_start_final and right_run:
                        preferred.append(right_run[i - right_start_final].expr)
                    elif i < left_len_final:
                        preferred.append(left_run[i].expr)
                    elif right_is_binary or right_is_unary:
                        preferred.append(_extrap_from(right_run, i, right_start_final, "right") or "pending")
                    else:
                        preferred.append("pending")

                # Fill remaining from left
                for i in range(N_BITS):
                    if preferred[i] == "pending":
                        if left_is_binary or left_is_unary:
                            preferred[i] = _extrap_from(left_run, i, 0, "left") or "?"
                        else:
                            preferred[i] = "?"
                    elif "?" in preferred[i][1:] and left_is_unary:
                        el = _extrap_from(left_run, i, 0, "left")
                        if el:
                            merged = list(preferred[i])
                            el_chars = list(el)
                            for j in range(1, min(len(merged), len(el_chars))):
                                if merged[j] == "?" and el_chars[j] != "?":
                                    merged[j] = el_chars[j]
                            preferred[i] = "".join(merged)
            else:
                # Left is longer or equal
                for i in range(N_BITS):
                    if i < left_len_final:
                        preferred.append(left_run[i].expr)
                    elif i >= right_start_final and right_run:
                        preferred.append(right_run[i - right_start_final].expr)
                    elif left_is_binary or left_is_unary:
                        preferred.append(_extrap_from(left_run, i, 0, "left") or "pending")
                    else:
                        preferred.append("pending")

                # Fill remaining from right
                for i in range(N_BITS):
                    if preferred[i] == "pending":
                        if right_is_binary or right_is_unary:
                            preferred[i] = _extrap_from(right_run, i, right_start_final, "right") or "?"
                        else:
                            preferred[i] = "?"
                    elif "?" in preferred[i][1:] and right_is_unary:
                        er = _extrap_from(right_run, i, right_start_final, "right")
                        if er:
                            merged = list(preferred[i])
                            er_chars = list(er)
                            for j in range(1, min(len(merged), len(er_chars))):
                                if merged[j] == "?" and er_chars[j] != "?":
                                    merged[j] = er_chars[j]
                            preferred[i] = "".join(merged)

            # Build best vector
            default_cand = RuleCandidate(DEFAULT_FAMILY, None, None, "default 1")
            best: List[RuleCandidate] = [default_cand] * N_BITS

            for i, rc in enumerate(left_run):
                best[i] = rc
            for i, rc in enumerate(right_run):
                best[right_start_final + i] = rc

            pending_indices = []
            per_bit_cat = {name: {} for name in SECTION_ORDER}

            for i in range(N_BITS):
                pref = preferred[i]
                if not pref.startswith("?") or pref == "?":
                    continue

                pending_indices.append(i)
                digits_str = pref[1:]
                pref_digits = [int(d) for d in digits_str if d != "?"]

                for section_name in SECTION_ORDER:
                    cands = all_matches[section_name][i]
                    if section_name in ("Identity", "NOT"):
                        found = [c for c in cands if c.primary in pref_digits]
                        if found:
                            per_bit_cat[section_name][i] = found
                    elif section_name == "Constant":
                        if cands:
                            per_bit_cat["Constant"][i] = list(cands)
                    else:
                        found_c = None
                        orderings = []
                        want_p = int(pref[1]) if len(pref) > 1 and pref[1] != "?" else None
                        want_s = int(pref[2]) if len(pref) > 2 and pref[2] != "?" else None
                        orderings.append((want_p, want_s))
                        if want_p is not None and want_s is not None and want_p != want_s:
                            orderings.append((want_s, want_p))
                        for wp, ws in orderings:
                            for c in cands:
                                if (wp is None or c.primary == wp) and (ws is None or c.secondary == ws):
                                    found_c = c
                                    break
                            if found_c is not None:
                                break
                        if found_c is not None:
                            per_bit_cat[section_name][i] = [found_c]

            # Perfect match category coverage
            chosen_cat = None
            for cat in SECTION_ORDER:
                is_perfect = (
                    chosen_cat is None
                    and bool(pending_indices)
                    and all(i in per_bit_cat[cat] for i in pending_indices)
                )
                if is_perfect:
                    chosen_cat = cat

            # Fill pending slots
            pending_set = set(pending_indices)
            for i in range(N_BITS):
                if i in pending_set:
                    if chosen_cat and i in per_bit_cat[chosen_cat]:
                        best[i] = per_bit_cat[chosen_cat][i][0]
                    else:
                        all_cands = []
                        for name in SECTION_ORDER:
                            if i in per_bit_cat[name]:
                                all_cands.extend(per_bit_cat[name][i])
                        if all_cands:
                            best[i] = all_cands[0]
                        else:
                            best[i] = default_cand

            # Apply rule to question
            ans_bits = []
            for i in range(N_BITS):
                ans_bits.append(_evaluate_rule(question_bits, best[i]))

            ans = "".join(ans_bits)
            return {
                "answer": ans,
                "confidence": 1.0 if not all(r.is_default for r in best) else 0.0,
                "metadata": {"parsed": parsed, "rules": [c.expr for c in best]}
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
