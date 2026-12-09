# APGI Validation Framework Makefile
# ==================================

ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

.PHONY: help clean run start run-script list-scripts gui-osf gui-validation gui-falsification \
        gui-protocols gui-tests gui-utils gui-theory test test-fast test-slow test-full gui-smoke lint format threshold-lint \
        lock lock-check install dev-install venv docs manifest manifest-check protocols-check

help:
	@echo "Available targets:"
	@echo "  venv           - Create virtual environment"
	@echo "  clean          - Remove temporary files and cache directories"
	@echo "  run APP=<name> - Run an application entry point (default: osf)"
	@echo "                   APP: cli, osf, validation, falsification, protocols, tests, utils, theory"
	@echo "  start          - Alias for 'make run' (accepts APP=<name>)"
	@echo "  gui-osf        - Launch the Open Science Framework GUI"
	@echo "  gui-validation - Launch the Validation GUI"
	@echo "  gui-falsification - Launch the Falsification GUI"
	@echo "  gui-protocols  - Launch the Protocols GUI"
	@echo "  gui-tests      - Launch the Tests GUI"
	@echo "  gui-utils      - Launch the Utilities GUI"
	@echo "  gui-theory     - Launch the Theory GUI"
	@echo "  run-script SCRIPT=<path> [ARGS='...'] - Run any Python script"
	@echo "  list-scripts   - List Python scripts in the repository"
	@echo "  test           - Run test suite (excludes slow protocol tests)"
	@echo "  test-fast      - Run fast test suite (< 5 minutes)"
	@echo "  test-slow      - Run only the long-running protocol tests"
	@echo "  test-full      - Run everything, slow tests included"
	@echo "  gui-smoke      - Instantiate every GUI against a real display"
	@echo "  lint           - Run linting and type checks (fails on error)"
	@echo "  format         - Auto-format with black and isort"
	@echo "  lock           - Regenerate requirements.lock"
	@echo "  lock-check     - Verify requirements.lock is current (CI gate)"
	@echo "  manifest       - Recompute all protocol SHA-256 hashes"
	@echo "  manifest-check - Check manifest for drift without writing (CI gate)"
	@echo "  protocols-check - Validate the 1.2.0 protocol specification release (CI gate)"
	@echo "  install        - Install package and dependencies"
	@echo "  dev-install    - Install in development mode"
	@echo "  docs           - Generate documentation"

venv:
	$(PYTHON) -m venv .venv

clean:
	@echo "Cleaning Python cache files and directories..."
	$(PYTHON) delete_pycache.py --cache-only --yes

# Run one of the supported application entry points. Keep this explicit so
# `make run` never launches every protocol or maintenance script by accident.
APP ?= osf
run:
	@case "$(APP)" in \
		cli) SCRIPT=main.py ;; \
		osf) SCRIPT=OSF_GUI.py ;; \
		validation) SCRIPT=Validation_GUI.py ;; \
		falsification) SCRIPT=Falsification_GUI.py ;; \
		protocols) SCRIPT=Protocols_GUI.py ;; \
		tests) SCRIPT=Tests_GUI.py ;; \
		utils) SCRIPT=Utils_GUI.py ;; \
		theory) SCRIPT=Theory_GUI.py ;; \
		*) echo "Unknown APP='$(APP)'. Choose: cli, osf, validation, falsification, protocols, tests, utils, theory"; exit 2 ;; \
	esac; \
	echo "Starting $$SCRIPT..."; \
	exec $(PYTHON) "$$SCRIPT"

start: run

# Direct aliases make the GUI launch commands easy to discover and remember.
gui-osf:
	$(MAKE) run APP=osf

gui-validation:
	$(MAKE) run APP=validation

gui-falsification:
	$(MAKE) run APP=falsification

gui-protocols:
	$(MAKE) run APP=protocols

gui-tests:
	$(MAKE) run APP=tests

gui-utils:
	$(MAKE) run APP=utils

gui-theory:
	$(MAKE) run APP=theory

# Run an individual script from the repository root, forwarding optional CLI
# arguments. This covers protocol, utility, release, and maintenance scripts.
run-script:
	@test -n "$(SCRIPT)" || { echo "Usage: make run-script SCRIPT=path/to/script.py [ARGS='...']"; exit 2; }
	@test -f "$(SCRIPT)" || { echo "Script not found: $(SCRIPT)"; exit 2; }
	@case "$(SCRIPT)" in *.py) ;; *) echo "SCRIPT must be a .py file: $(SCRIPT)"; exit 2 ;; esac
	$(PYTHON) "$(SCRIPT)" $(ARGS)

list-scripts:
	find . -type f -name '*.py' -not -path './.venv/*' -not -path './.git/*' | sort

# Headless suite, then the GUI operation tests on a real display (xvfb-run on Linux);
# the 55% coverage gate (pytest.ini) is enforced on the combined data, as in CI.
test:
	$(PYTHON) -m pytest -m "not slow" --cov-fail-under=0
	APGI_REAL_TKINTER=1 $(XVFB) $(PYTHON) -m pytest -p no:randomly --cov-append \
		tests/test_gui_real_tk_operation.py tests/test_gui_smoke_cross_platform.py tests/test_gui_coverage_improvement.py

ifeq ($(OS),Windows_NT)
XVFB :=
else
XVFB := $(shell command -v xvfb-run >/dev/null 2>&1 && echo "xvfb-run -a")
endif

test-fast:
	@echo "Running fast test suite (< 5 minutes)..."
	$(PYTHON) -m pytest -c pytest-fast.ini --ignore=tests/comprehensive

test-slow:
	@echo "Running long-running protocol tests..."
	$(PYTHON) -m pytest -m "slow" --no-cov --timeout=1800

test-full:
	@echo "Running full test suite (slow tests included)..."
	$(PYTHON) -m pytest tests/ --ignore=tests/comprehensive

gui-smoke:
	@echo "Instantiating every GUI against a real display..."
	APGI_REAL_TKINTER=1 $(XVFB) $(PYTHON) -m pytest tests/test_gui_smoke_cross_platform.py tests/test_gui_real_tk_operation.py -v --no-cov

# Checks are gates, not suggestions: each one fails the target on error.
# These previously ended in `|| true` or `--exit-zero`, so `make lint` could
# not fail no matter what the tools reported.
lint:
	@echo "Checking formatting (black)..."
	$(PYTHON) -m black --check .
	@echo "Checking import order (isort)..."
	$(PYTHON) -m isort --check-only .
	@echo "Linting (ruff)..."
	$(PYTHON) -m ruff check .
	@echo "Type checking (mypy)..."
	$(PYTHON) -m mypy utils/ apgi_core/
	$(MAKE) threshold-lint

format:
	$(PYTHON) -m black .
	$(PYTHON) -m isort .

threshold-lint:
	$(PYTHON) utils/threshold_lint.py

# --no-header keeps the output independent of the destination filename, so the
# check below compares resolved versions rather than the command that produced
# them.
UV_COMPILE = uv pip compile requirements.txt --python-version 3.11 --no-header

lock:
	@echo "Regenerating requirements.lock for Python 3.11..."
	$(UV_COMPILE) --output-file requirements.lock

# Checks that every declared requirement is pinned and that each pin satisfies
# its version specifiers. A byte-for-byte diff against a fresh resolution would
# instead fail whenever any transitive dependency publishes a release, which
# says nothing about this repository.
lock-check:
	@echo "Verifying requirements.lock is consistent with requirements.txt..."
	$(PYTHON) -m utils.check_lockfile

manifest:
	@echo "Refreshing protocol manifest hashes..."
	$(PYTHON) -m utils.protocol_manifest --refresh

manifest-check:
	@echo "Checking protocol manifest for drift..."
	$(PYTHON) -m utils.protocol_manifest --check

protocols-check:
	@echo "Validating protocol specification release 1.2.0..."
	$(PYTHON) scripts/validate_protocols.py

install: venv
	.venv/bin/pip install .

dev-install: venv
	.venv/bin/pip install -e .

docs:
	@echo "Generating documentation..."
	@echo "Converting Markdown to HTML..."
	@command -v pandoc >/dev/null 2>&1 || { echo "pandoc not installed. Install with: brew install pandoc (macOS) or apt install pandoc (Ubuntu)"; exit 1; }
	@pandoc docs/APGI_Equations.md -o docs/APGI_Equations.html --metadata title="APGI Equations" --css=github-markdown.css
	@pandoc docs/APGI-Parameter-Specifications.md -o docs/APGI-Parameter-Specifications.html --metadata title="APGI Parameter Specifications" --css=github-markdown.css
	@pandoc docs/APGI-Empirical-Credibility-Roadmap.md -o docs/APGI-Empirical-Credibility-Roadmap.html --metadata title="APGI Empirical Credibility Roadmap" --css=github-markdown.css
	@pandoc docs/APGI-Falsification-Criteria.md -o docs/APGI-Falsification-Criteria.html --metadata title="APGI Falsification Criteria" --css=github-markdown.css
	@pandoc docs/Tutorial.md -o docs/Tutorial.html --metadata title="APGI Tutorial" --css=github-markdown.css
	@pandoc docs/Innovations.md -o docs/Innovations.html --metadata title="APGI Innovations" --css=github-markdown.css
	@pandoc docs/Innovations-Software-Implementation.md -o docs/Innovations-Software-Implementation.html --metadata title="APGI Software Implementation" --css=github-markdown.css
	@pandoc docs/Multimodal-Integration.md -o docs/Multimodal-Integration.html --metadata title="APGI Multimodal Integration" --css=github-markdown.css
	@echo "Documentation generated in docs/ directory"
	@echo "Open HTML files in a web browser to view"
