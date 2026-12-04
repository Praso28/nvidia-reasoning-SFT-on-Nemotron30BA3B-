// Runs this repo's own solvers and trace builders in the browser through Pyodide.
// The Python sources are copied next to this page at build time (docs/build_site.py).
const PYODIDE_URL = "https://cdn.jsdelivr.net/npm/pyodide@0.29.5/";

export const GLUE = `
import json, os, sys
sys.path.insert(0, os.getcwd())
from src.pipeline.registry import GENERATORS, build_trace, detect_category, solve, trace_answer

def demo_generate(category, difficulty, seed):
    s = GENERATORS[category](difficulty=int(difficulty), seed=int(seed))
    return json.dumps({"prompt": s["prompt"], "answer": str(s["answer"])})

def demo_run(prompt):
    category = detect_category(prompt)
    solved = solve(prompt, category)
    trace = build_trace(prompt, category)
    return json.dumps({
        "category": category,
        "solver_answer": solved.get("answer", ""),
        "trace": trace or "",
        "trace_answer": trace_answer(trace) or "",
    })
`;

export async function loadSources(pyodide, base = "py/") {
  const files = await (await fetch(base + "manifest.json")).json();
  await Promise.all(
    files.map(async (rel) => {
      const text = await (await fetch(base + rel)).text();
      pyodide.FS.mkdirTree(rel.split("/").slice(0, -1).join("/"));
      pyodide.FS.writeFile(rel, text);
    }),
  );
  return files.length;
}

export async function boot() {
  const { loadPyodide } = await import(PYODIDE_URL + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  await loadSources(pyodide);
  pyodide.runPython(GLUE);
  return {
    generate: (category, difficulty, seed) =>
      JSON.parse(pyodide.globals.get("demo_generate")(category, difficulty, seed)),
    run: (prompt) => JSON.parse(pyodide.globals.get("demo_run")(prompt)),
  };
}
