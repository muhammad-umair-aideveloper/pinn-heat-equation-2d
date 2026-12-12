PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe
CONFIG ?= configs/default.yaml
RUN ?= results

.PHONY: install test lint format train evaluate visualize ablate

install:
	$(PIP) install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src/ tests/

format:
	$(PYTHON) -m ruff format src/ tests/

train:
	$(PYTHON) src/train.py --config $(CONFIG)

evaluate:
	$(PYTHON) src/evaluate.py --run-dir $(RUN)

visualize:
	$(PYTHON) src/visualize.py --run-dir $(RUN)

ablate:
	$(PYTHON) scripts/run_experiments.py
	$(PYTHON) scripts/aggregate_results.py
	$(PYTHON) scripts/plot_comparison.py
