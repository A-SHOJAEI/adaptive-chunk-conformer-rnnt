PIP ?= .venv/bin/pip
SHELL := /usr/bin/env bash

PYTHON ?= .venv/bin/python
VENV_DIR ?= .venv
PIP := $(VENV_DIR)/bin/pip
PY := $(VENV_DIR)/bin/python
CONFIG ?= configs/smoke.yaml
PYTHONPATH_VALUE := src

.PHONY: setup data train eval report all

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	./scripts/setup_venv.sh "$(PYTHON)" "$(VENV_DIR)"
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt

data: setup
	PYTHONPATH=$(PYTHONPATH_VALUE) $(PY) -m adaptive_chunk_conformer_rnnt.cli data --config $(CONFIG)

train: setup
	PYTHONPATH=$(PYTHONPATH_VALUE) $(PY) -m adaptive_chunk_conformer_rnnt.cli train --config $(CONFIG)

eval: setup
	PYTHONPATH=$(PYTHONPATH_VALUE) $(PY) -m adaptive_chunk_conformer_rnnt.cli eval --config $(CONFIG)

report: setup
	PYTHONPATH=$(PYTHONPATH_VALUE) $(PY) -m adaptive_chunk_conformer_rnnt.report --results artifacts/results.json --output artifacts/report.md

all: data train eval report
