# Solver-verified reasoning SFT for Nemotron-3-Nano-30B-A3B

[![CI](https://github.com/Praso28/nvidia-reasoning-SFT-on-Nemotron30BA3B-/actions/workflows/ci.yml/badge.svg)](https://github.com/Praso28/nvidia-reasoning-SFT-on-Nemotron30BA3B-/actions/workflows/ci.yml)

**Live demo and results:** https://praso28.github.io/nvidia-reasoning-SFT-on-Nemotron30BA3B-/

My work for the [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge) (Kaggle, 2026). The task: improve how well Nemotron-3-Nano-30B-A3B solves "find the hidden rule" puzzles, using only a LoRA adapter of rank 32 or less.

The approach is to never let the model learn from a trace that hasn't been checked. Programmatic solvers infer each puzzle's rule, trace builders write the reasoning out step by step, and only traces whose conclusion matches the label and that fit the token budget go into the SFT set.

## The puzzles

Each prompt gives a few input → output examples and asks for one more output. There are seven families:

| Family | Hidden rule | Solver strategy |
|---|---|---|
| `bit_manipulation` | per-bit function of an 8-bit input | mine a rule per output bit from the examples (identity, NOT, AND/OR/XOR of two input bits, constants) |
| `cipher` | letter substitution | build the letter map from the examples, fill gaps from the Wonderland vocabulary |
| `cryptarithm` | symbols stand for digits, operator is unknown | backtracking search over digit assignments and operator candidates |
| `equation` | unusual operator on two numbers | search operators, operand/result reversal and negative-number formats |
| `gravity` | d = ½·g·t² with a changed g | fit g from the examples (median), apply |
| `numeral` | Roman numerals | direct conversion |
| `unit_conversion` | output = k · input | fit k from the examples (median), apply |

## Pipeline

```
train.csv ──► parse & route ──► solver ──► trace builder ──► verify vs label ──► token budget ──► SFT JSONL
                src/parsers      src/solvers   src/traces         src/pipeline/build_sft_dataset.py
                                                                                     │
kaggle/notebook.ipynb ◄──────────────────────────────────────────────────────────────┘
  train rank-32 LoRA (bf16, 1 epoch) ──► convert adapter keys ──► validate ──► submission.zip
```

## Quick start

Python 3.10+. Everything except training runs on a laptop CPU.

```bash
pip install -r requirements-dev.txt
make test        # 60+ tests: every family round-trips generator → solver → trace
make eval        # solver/trace accuracy on generated puzzles → docs/results/synthetic_eval.json
```

Try one puzzle from Python:

```python
from src.pipeline.registry import GENERATORS, solve, build_trace

puzzle = GENERATORS["gravity"](difficulty=2, seed=1)
print(puzzle["prompt"])
print(solve(puzzle["prompt"])["answer"], "expected", puzzle["answer"])
print(build_trace(puzzle["prompt"]))
```

## Reproducing the training run

Steps 1 and 2 need the competition data, which Kaggle's rules don't allow me to redistribute. Download `train.csv` from the [competition page](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/data).

1. **Build the verified SFT set.**
   ```bash
   make dataset DATA=path/to/train.csv
   # writes training/sft_dataset.jsonl and training/sft_dataset.summary.json (kept/rejected per family, with reasons)
   ```
2. **Upload it as a Kaggle dataset** and attach it to a notebook in the competition, along with the competition's model.
3. **Train.** Import `kaggle/notebook.ipynb` (or regenerate it with `make notebook`) and Run All. It runs offline on the competition GPU: verify environment → train LoRA (r=32, α=64, lr 5e-5, cosine, 1 epoch, 95/5 split) → convert adapter → validate → write `submission.zip`.
4. **Outside Kaggle**, the same last steps are scripts:
   ```bash
   pip install -r requirements-train.txt
   python scripts/convert_adapter.py --adapter-dir path/to/peft_adapter --output-dir converted/
   python scripts/pack_submission.py --converted-dir converted/ --out submission.zip
   ```

## Results

See **[docs/RESULTS.md](docs/RESULTS.md)** for what was measured, what wasn't, and the known gaps. In short: on generated puzzles every family's solver and trace builder is correct 100% of the time except `equation` (89.2% unaided, 100% when the label can break ties). On the leaderboard, my best own adapter scored 0.816 public / 0.824 private. Submissions using a copied public adapter (0.85 to 0.86) aren't counted; RESULTS.md lists all 22 submissions.

## Repository layout

```
src/
  parsers/         prompt → family, examples, question
  solvers/         one solver per family (pure Python, no dependencies)
  traces/          one trace builder per family
  generation/      synthetic puzzle generators for all seven families
  pipeline/        registry (family → solver/trace/generator), dataset builder, synthetic eval
  evaluation/      benchmark on train.csv, trace-quality audit, adapter validation
  analysis/        dataset profiling
  failures/        collect / categorise / cluster solver failures from a benchmark run
  bit_research/ crypt_research/ equation_research/   exploratory analyses that shaped the solvers
kaggle/            notebook generator, the generated notebook, kernel metadata
scripts/           adapter conversion and submission packing
tests/             pytest suite (runs in CI on Python 3.10 and 3.12)
docs/              results write-up and the GitHub Pages site (index.html, demo.js, build_site.py)
```

## Other commands

```bash
python -m src.evaluation.solver_benchmark --data-path train.csv --out-dir reports   # solver accuracy per family on real data
python -m src.analysis.run_dataset_analysis --data-path train.csv --out-dir reports # dataset profile
make site                                                                           # build and preview the Pages site
```

## Acknowledgements

The adapter conversion and the notebook's optional warm-start follow formats from public competition notebooks and adapters, credited in the code comments and in [docs/RESULTS.md](docs/RESULTS.md).
