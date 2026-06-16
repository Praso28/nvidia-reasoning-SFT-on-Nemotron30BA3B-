import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Mapping from compaction summary next steps
mapping = {'\\': 3, '$': 4, ')': 1, '^': 2, '}': 9, '!': 5, '#': 7, '<': 0, '>': 6, '/': 5, '(': 2}

def get_candidates(a_val, b_val, rev_ops, rev_res):
    sa = f"{a_val:02d}"
    sb = f"{b_val:02d}"
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta)
    ctb_val = int(ctb)
    out = {}
    for name, res in _common_candidates(cta_val, ctb_val, cta, ctb):
        out[name] = _rev(res) if rev_res else res
    for name, res in _rare_candidates(cta_val, ctb_val, cta, ctb):
        out[name] = _rev(res) if rev_res else res
    return out

# Equations:
# Eq1: # } ` ) $ = } \
# Eq2: $ < ( > / = ( ^ /
# Eq3: ! } & # < = $ ) ^ }
# Eq4: > \ ` # # = ) $ <
# Eq5 (query + gt): \ $ & \ \ = ) ) ^ )

eqs = [
    ("#}", ")$", "`", "}\\"),
    ("$<", ">/", "(", "(^/"),
    ("!}", "#<", "&", "$)^}"),
    (">\\", "##", "`", ")$<"),
    ("\\$", "\\\\", "&", "))^)")
]

reversal_combos = [(True, True), (False, False), (True, False), (False, True)]

# Let's check if there exist operator assignments under mapping
for op in ["`", "(", "&"]:
    print(f"\nChecking op: {op}")
    op_eqs = [eq for eq in eqs if eq[2] == op]
    
    # We want to find a single (op_name, rev_ops, rev_res) for this op
    solutions = []
    for rev_ops, rev_res in reversal_combos:
        # Check all possible op names
        # Let's find names that work for ALL op_eqs
        first_eq = op_eqs[0]
        # Evaluate first_eq
        a_str = "".join(str(mapping[c]) for c in first_eq[0])
        b_str = "".join(str(mapping[c]) for c in first_eq[1])
        out_expected = "".join(str(mapping[c]) for c in first_eq[3])
        
        cands = get_candidates(int(a_str), int(b_str), rev_ops, rev_res)
        for name, res in cands.items():
            if res == out_expected:
                # Check if this name works for all other eqs of this op
                works_all = True
                for eq in op_eqs[1:]:
                    ax_str = "".join(str(mapping[c]) for c in eq[0])
                    bx_str = "".join(str(mapping[c]) for c in eq[1])
                    outx_expected = "".join(str(mapping[c]) for c in eq[3])
                    cx = get_candidates(int(ax_str), int(bx_str), rev_ops, rev_res)
                    if cx.get(name) != outx_expected:
                        works_all = False
                        break
                if works_all:
                    solutions.append((name, rev_ops, rev_res))
                    
    print(f"Solutions for {op}: {solutions}")
