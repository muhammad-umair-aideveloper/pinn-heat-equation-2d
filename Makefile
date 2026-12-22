PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe
CONFIG ?= configs/default.yaml
RUN ?= results
FULL_EPOCHS ?= 500
FULL_SEEDS ?= 0
METHODS ?= baseline fourier adaptive fourier_adaptive rar
DAY9_METHODS ?= baseline hard_constraints source_term multimode_ic
DAY9_SEEDS ?= 0 1 2
DAY9_EPOCHS ?= 5000
DAY9_RUNS ?= results/ablations-day9
DAY9_QUICK_RUNS ?= results/ablations-day9-quick
DAY9_QUICK_EPOCHS ?= 3
DAY9_QUICK_N_PDE ?= 256

.PHONY: help install test lint format train evaluate visualize compare ablate ablate-quick ablate-full ablate-day9 ablate-day9-quick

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
	@echo   ablate-day9   Run matched Day 9 experiments and summaries
	@echo   ablate-day9-quick  Run one-seed Day 9 smoke experiments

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

ablate-day9:
	$(PYTHON) scripts/run_experiments.py --epochs $(DAY9_EPOCHS) --seeds $(DAY9_SEEDS) --only $(DAY9_METHODS) --output-root $(DAY9_RUNS)
	$(PYTHON) scripts/aggregate_results.py --input-root $(DAY9_RUNS) --output-csv results/day9-full/summary.csv --day9
	$(PYTHON) scripts/plot_comparison.py --summary-csv results/day9-full/summary.csv --figures-dir docs/figures/day9-full --day9

ablate-day9-quick:
	$(PYTHON) scripts/run_experiments.py --epochs $(DAY9_QUICK_EPOCHS) --n-pde $(DAY9_QUICK_N_PDE) --seeds 0 --only $(DAY9_METHODS) --output-root $(DAY9_QUICK_RUNS)
	$(PYTHON) scripts/aggregate_results.py --input-root $(DAY9_QUICK_RUNS) --output-csv results/day9-quick/summary.csv --day9
	$(PYTHON) scripts/plot_comparison.py --summary-csv results/day9-quick/summary.csv --figures-dir docs/figures/day9-quick --day9

.PHONY: sweep sweep-quick

sweep:
	$(PYTHON) scripts/run_sweep.py
	$(PYTHON) scripts/aggregate_sweep.py
	$(PYTHON) scripts/plot_sweep.py

sweep-quick:
	$(PYTHON) scripts/run_sweep.py --seeds 0 --epochs 50
	$(PYTHON) scripts/aggregate_sweep.py
	$(PYTHON) scripts/plot_sweep.py

.PHONY: queue queue-dry

queue:
	$(PYTHON) scripts/run_queue.py --epochs $(EPOCHS) --seeds $(SEEDS)

queue-dry:
	$(PYTHON) scripts/run_queue.py --dry-run
