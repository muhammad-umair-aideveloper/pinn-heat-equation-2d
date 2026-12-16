PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe
CONFIG ?= configs/default.yaml
RUN ?= results
FULL_EPOCHS ?= 500
FULL_SEEDS ?= 0
METHODS ?= baseline fourier adaptive fourier_adaptive rar

.PHONY: help install test lint format train evaluate visualize compare ablate ablate-quick ablate-full

help:
	@echo Available targets:
	@echo   help          List all Make targets
	@echo   install       Install development dependencies
	@echo   test          Run the test suite
	@echo   lint          Check Python code with Ruff
	@echo   format        Format Python code with Ruff
	@echo   train         Train the PINN
	@echo   evaluate      Evaluate a run against the exact solution
	@echo   visualize     Create the heat evolution visualization
	@echo   compare       Compare PINN and finite-difference solutions
	@echo   ablate        Run the configured ablation experiments
	@echo   ablate-quick  Run a short baseline experiment
	@echo   ablate-full   Run configured full ablation experiments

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
