PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe
CONFIG ?= configs/default.yaml
RUN ?= results
FULL_EPOCHS ?= 500
FULL_SEEDS ?= 0
METHODS ?= baseline fourier adaptive fourier_adaptive rar

.PHONY: install test lint format train evaluate visualize compare ablate ablate-quick ablate-full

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

compare:
	$(PYTHON) scripts/compare_fdm.py $(if $(filter results,$(RUN)),,--run-dir $(RUN))

ablate:
	$(PYTHON) scripts/run_experiments.py
	$(PYTHON) scripts/aggregate_results.py
	$(PYTHON) scripts/plot_comparison.py

ablate-quick:
	$(PYTHON) scripts/run_experiments.py --epochs 100 --seeds 0 --only baseline

ablate-full:
	$(PYTHON) scripts/run_experiments.py --epochs $(FULL_EPOCHS) --seeds $(FULL_SEEDS) --only $(METHODS)
	$(PYTHON) scripts/aggregate_results.py
	$(PYTHON) scripts/plot_comparison.py
