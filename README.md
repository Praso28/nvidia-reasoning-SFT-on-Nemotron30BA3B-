# NVIDIA Reasoning Challenge 2026

This repository contains my work for the NVIDIA Reasoning Challenge 2026. It brings together dataset analysis, category-specific solvers, trace generation, synthetic data creation, and training experiments used to study and improve reasoning performance on the benchmark.

## What’s here

- `src/analysis`: dataset profiling, coverage checks, and report generation
- `src/solvers`: programmatic solvers for cryptarithm, equation, numeral, unit conversion, binary, gravity, cipher, and bit-style tasks
- `src/generation`: synthetic data generation and augmentation utilities
- `src/traces`: reasoning trace builders used to turn solved examples into training targets
- `src/training`: downstream training and adapter preparation code
- `reports`: generated CSV summaries and audit reports
- `scratch*`: investigation scripts, ablations, and one-off validation helpers

## Typical workflow

1. Audit the dataset and solver coverage.
2. Generate or refine traces for solvable examples.
3. Build SFT datasets from the verified outputs.
4. Run adapter or training experiments.
5. Package the final submission artifacts.

## Setup

Install the Python dependencies from the project root:

```bash
pip install -r requirements.txt
```

## Common commands

Run the dataset analysis:

```bash
python -m src.analysis.run_dataset_analysis --data-path /path/to/train.csv --out-dir reports
```

Inspect solver or trace scripts from `scratch/` when debugging category-specific behavior.

## Notes

- Generated reports and training artifacts are ignored by default in `.gitignore`.
- Scratch files are kept for reproducibility and investigation, but only the relevant cleaned outputs should be pushed.
