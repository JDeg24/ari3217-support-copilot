PYTHON ?= $(if $(wildcard .venv-macos/bin/python),.venv-macos/bin/python,python3)
export PYTHONPATH := $(CURDIR)/src
.PHONY: install freeze compare lint test validate gate ci
.NOTPARALLEL:

install:
	$(PYTHON) -m pip install -c requirements.txt '.[dev]'

freeze:
	$(PYTHON) -m support_copilot.holdout

compare:
	@$(PYTHON) -m support_copilot.compare

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) -m support_copilot.validate

gate:
	$(PYTHON) -m support_copilot.gate

ci: lint kg-check test validate gate

.PHONY: kg-check
kg-check:
	$(PYTHON) -m support_copilot.graph
