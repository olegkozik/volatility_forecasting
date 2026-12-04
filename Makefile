# Research Note 1.1: GNU Make shortcuts. Run from the repository root.
# The settings in config.py remain unchanged: flags are overridden in-process.
.DEFAULT_GOAL := all

PYTHON ?= python3
VENV := .venv
VENV_PY := $(VENV)/bin/python
DEPS_STAMP := $(VENV)/.requirements-installed

.PHONY: help install all run validate tune test

help:
	@echo "make all         Prepare .venv, install dependencies, then validate -> tune -> test"
	@echo "make validate    Run walk-forward validation (also generates figures)"
	@echo "make tune        Tune, select configurations and validate them (OLS requires baseline validation)"
	@echo "make test        Run held-out test using saved selections"
	@echo "make run         Run main.py with flags from config.py"

$(VENV_PY):
	$(PYTHON) -m venv $(VENV)

$(DEPS_STAMP): requirements.txt | $(VENV_PY)
	$(VENV_PY) -m pip install -r requirements.txt
	@touch $(DEPS_STAMP)

install: $(DEPS_STAMP)

all: install
	$(VENV_PY) -c "import config; config.VALIDATION=config.TUNING=config.TEST=1; import main; main.main()"

run: install
	$(VENV_PY) main.py

validate: install
	$(VENV_PY) -c "import config; config.TUNING=0; config.VALIDATION=1; config.TEST=0; import main; main.main()"

tune: install
	$(VENV_PY) -c "import config; config.TUNING=1; config.VALIDATION=0; config.TEST=0; import main; main.main()"


test: install
	$(VENV_PY) -c "import config; config.TUNING=0; config.VALIDATION=0; config.TEST=1; import main; main.main()"
