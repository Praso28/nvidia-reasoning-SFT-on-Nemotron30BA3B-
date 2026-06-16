"""Deep-check that every cell source is a proper list of strings (each ending with \\n except last)."""
import json

nb = json.load(open("competition_notebook.ipynb", encoding="utf-8"))
ok = True
for i, c in enumerate(nb["cells"]):
    src = c["source"]
    assert isinstance(src, list), f"Cell {i}: source is not a list!"
    for j, line in enumerate(src):
        assert isinstance(line, str), f"Cell {i}, line {j}: not a string!"
        is_last = (j == len(src) - 1)
        if not is_last and not line.endswith("\n"):
            print(f"  WARNING Cell {i}, line {j} missing \\n: {repr(line[:60])}")
            ok = False
        if is_last and line.endswith("\n"):
            print(f"  NOTE Cell {i}, last line ends with \\n (fine but unusual)")
    print(f"Cell {i} ({c['cell_type']}): {len(src)} lines — OK")

if ok:
    print("\nAll cells properly formatted for Jupyter/Kaggle import.")
else:
    print("\nSome lines missing \\n — may cause import issues.")
