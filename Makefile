# Systemic financial contagion research engine - common tasks.
# PYTHONPATH is set explicitly so commands work even where editable-install .pth
# files are skipped (macOS marks some .pth files hidden; Python >= 3.13 ignores them).
PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: help install data test lint fast standard full audit report dashboard clean-results

help:
	@echo "install | data | test | lint | fast | standard | full | audit | report | dashboard | clean-results"

install:
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[dev,dashboard,report]"

data:            ## download + process public data (OSFI, Bank of Canada, StatCan, FRED, Yahoo)
	$(PY) -m systemic_risk.cli data download
	$(PY) -m systemic_risk.cli data process
	$(PY) -m systemic_risk.cli data validate

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts dashboard

fast:            ## ~3 min smoke run of every experiment
	$(PY) scripts/run_experiments.py --mode fast

standard:        ## results reported in the paper
	$(PY) scripts/run_experiments.py --mode standard

full:            ## 100k-path convergence etc. (slow)
	$(PY) scripts/run_experiments.py --mode full

audit:           ## methodological audit (e18; METHODOLOGY.md section 14)
	$(PY) scripts/run_experiments.py --mode standard --only e18_audit

report:          ## numbers/tables -> paper, consulting report, executive summary, slides (needs tectonic for PDFs)
	$(PY) -m systemic_risk.cli report

dashboard:
	$(PY) -m streamlit run dashboard/app.py

clean-results:
	rm -rf results/e* figures/f*
