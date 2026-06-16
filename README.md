NVIDIA Nemotron Research Pipeline

This repository scaffolds a dataset intelligence and solver development pipeline for the Nemotron reasoning challenge.

Structure
- src/analysis: dataset analysis scripts
- src/solvers: programmatic solvers per category
- src/generation: synthetic data factory
- src/traces: reasoning trace generators
- src/training: training pipeline (after analysis)
- reports: generated CSV and visual reports
- outputs: intermediate artifacts

Run the dataset analysis from the project root:

```bash
python -m src.analysis.run_dataset_analysis --data-path /path/to/train.csv --out-dir reports
```
