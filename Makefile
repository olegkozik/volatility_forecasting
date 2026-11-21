# Experiment 01: GNU Make shortcuts. Run from the repository root.
# The settings in config.py remain unchanged: flags are overridden in-process.
.DEFAULT_GOAL := all

PYTHON ?= python3
VENV := .venv
VENV_PY := $(VENV)/bin/python
DEPS_STAMP := $(VENV)/.requirements-installed

.PHONY: help install all run validate tune ensembles test live check-validation

help:
	@echo "make all         Prepare .venv, install dependencies, then validate -> tune -> ensembles -> test"
	@echo "make validate    Run walk-forward validation (also generates figures)"
	@echo "make tune        Run hyperparameter tuning (validation reports optional for reference metrics)"
	@echo "make ensembles   Run ensemble evaluation independently"
	@echo "make test        Run held-out test (requires validation reports)"
	@echo "make live        Start continuous live forecasts (Ctrl+C to stop)"
	@echo "make run         Run main.py with flags from config.py"

$(VENV_PY):
	$(PYTHON) -m venv $(VENV)

$(DEPS_STAMP): requirements.txt | $(VENV_PY)
	$(VENV_PY) -m pip install -r requirements.txt
	@touch $(DEPS_STAMP)

install: $(DEPS_STAMP)

# Sequential commands even when caller uses `make -j`.
# Tuning does NOT automatically rewrite ALGORITHMS_TEST in config.py.
all: install
	$(MAKE) validate
	$(MAKE) tune
	$(MAKE) ensembles
	$(MAKE) test

run: install
	$(VENV_PY) main.py

validate: install
	$(VENV_PY) -c "import config; config.LIVE=0; config.TUNING=0; config.VALIDATION=1; config.ENSEMBLES=0; config.TEST=0; import main; main.main()"

tune: install
	$(VENV_PY) -c "import config; config.LIVE=0; config.TUNING=1; config.VALIDATION=0; config.ENSEMBLES=0; config.TEST=0; import main; main.main()"

ensembles: install
	$(VENV_PY) -c "import config; config.LIVE=0; config.TUNING=0; config.VALIDATION=0; config.ENSEMBLES=1; config.TEST=0; import main; main.main()"

# export_test_report appends Test / Predictions to existing validation workbooks.
# Stop early with an actionable message instead of wasting hours on model fits.
check-validation: install
	@$(VENV_PY) -c "from pathlib import Path; import sys, config; missing = [str(Path(config.ROOT) / 'reports' / (sym + '_results.xlsx')) for sym in config.SYMBOLS if not (Path(config.ROOT) / 'reports' / (sym + '_results.xlsx')).is_file()]; print('ERROR: Missing validation report(s): ' + ', '.join(missing) + '. Run make validate or make all first.' if missing else 'Validation reports: OK'); sys.exit(bool(missing))"

test: check-validation
	$(VENV_PY) -c "import config; config.LIVE=0; config.TUNING=0; config.VALIDATION=0; config.ENSEMBLES=0; config.TEST=1; import main; main.main()"

# The live loop never participates in `all` because it runs until interrupted.
live: install
	$(VENV_PY) -c "import config; config.LIVE=1; config.UPDATE_DATA=1; config.TUNING=0; config.VALIDATION=0; config.ENSEMBLES=0; config.TEST=0; import main; main.main()"
