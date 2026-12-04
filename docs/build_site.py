"""Assemble the GitHub Pages site into _site/.

The page is static HTML plus the repo's own pure-Python solver code, which the
browser runs through Pyodide. Copying src/ at build time (instead of committing a
second copy under docs/) means the demo always runs exactly the code in this commit.

Usage:
    python docs/build_site.py            # writes _site/
    python -m http.server -d _site 8000  # preview at http://localhost:8000
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

# Only the dependency-free packages the demo imports.
DEMO_PACKAGES = ["parsers", "solvers", "traces", "generation", "pipeline", "evaluation"]
SKIP = {"solver_benchmark.py", "trace_quality.py", "validate_adapter.py", "build_sft_dataset.py", "synthetic_eval.py"}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "docs", OUT, ignore=shutil.ignore_patterns("build_site.py", "__pycache__"))

    files = ["src/__init__.py"]
    for pkg in DEMO_PACKAGES:
        for path in sorted((ROOT / "src" / pkg).iterdir()):
            if path.name in SKIP or path.suffix not in (".py", ".txt"):
                continue
            files.append(path.relative_to(ROOT).as_posix())

    for rel in files:
        dest = OUT / "py" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dest)
    (OUT / "py" / "manifest.json").write_text(json.dumps(files, indent=1) + "\n", encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"Wrote {len(files)} source files and the page to {OUT}")


if __name__ == "__main__":
    main()
