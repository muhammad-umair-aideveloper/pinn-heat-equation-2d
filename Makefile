PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe

.PHONY: install test lint format train evaluate visualize

install:
	$(PIP) install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src/ tests/

format:
	$(PYTHON) -m ruff format src/ tests/

train:
	$(PYTHON) src/train.py

evaluate:
	$(PYTHON) src/evaluate.py

visualize:
	$(PYTHON) src/visualize.py
