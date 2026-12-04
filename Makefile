PY ?= python

.PHONY: install test lint eval dataset notebook site

install:            ## install CPU + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

test:               ## run the test suite
	$(PY) -m pytest

lint:
	ruff check src scripts tests

eval:               ## solver/trace accuracy on generated puzzles (no data needed)
	$(PY) -m src.pipeline.synthetic_eval --per-difficulty 200 --out docs/results/synthetic_eval.json

dataset:            ## build the verified SFT dataset (needs DATA=path/to/train.csv)
	$(PY) -m src.pipeline.build_sft_dataset --data-path $(DATA) --out training/sft_dataset.jsonl

notebook:           ## regenerate kaggle/notebook.ipynb from kaggle/build_notebook.py
	$(PY) kaggle/build_notebook.py

site:               ## build the GitHub Pages site into _site/ and serve it on :8000
	$(PY) docs/build_site.py && $(PY) -m http.server -d _site 8000
