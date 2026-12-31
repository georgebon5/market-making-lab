# ── market-making-lab convenience targets ─────────────────────────────────────
# Usage: make <target>
# All Python commands run in the directory that contains this Makefile.

PYTHON      ?= python3
BUILD_DIR   ?= build
BUILD_TYPE  ?= Release
CMAKE_EXTRA ?=

.PHONY: all build test bench eval stress lint typecheck fmt clean help bootstrap walk-forward scan correlation attribution pytest pytest-cov

all: build test

# ── C++ ───────────────────────────────────────────────────────────────────────

configure:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
	      -DMML_BUILD_PYTHON=OFF -DMML_BUILD_BENCH=OFF \
	      -G Ninja $(CMAKE_EXTRA)

build:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
	      -DMML_BUILD_PYTHON=OFF -DMML_BUILD_BENCH=OFF \
	      -G Ninja $(CMAKE_EXTRA)
	cmake --build $(BUILD_DIR) --parallel

build-python:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
	      -DMML_BUILD_PYTHON=ON -DMML_BUILD_BENCH=OFF \
	      -G Ninja $(CMAKE_EXTRA)
	cmake --build $(BUILD_DIR) --parallel

test: build
	./$(BUILD_DIR)/mml_tests --reporter compact

bench: build
	cmake -B $(BUILD_DIR) -DMML_BUILD_BENCH=ON -G Ninja $(CMAKE_EXTRA)
	cmake --build $(BUILD_DIR) --target mml_bench --parallel
	./$(BUILD_DIR)/mml_bench

eval: build
	./$(BUILD_DIR)/mml_eval

asan:
	cmake -B build_asan -DCMAKE_BUILD_TYPE=Debug \
	      -DMML_SANITIZERS=ON -DMML_BUILD_PYTHON=OFF -G Ninja $(CMAKE_EXTRA)
	cmake --build build_asan --parallel
	./build_asan/mml_tests --reporter compact

# ── Python ────────────────────────────────────────────────────────────────────

train:
	$(PYTHON) python/train_ppo.py

eval-rl:
	$(PYTHON) python/eval_rl.py

stress:
	$(PYTHON) python/stress_test.py

stress-fast:
	$(PYTHON) python/stress_test.py --fast

regime:
	$(PYTHON) python/regime_analysis.py

bootstrap:
	$(PYTHON) python/bootstrap.py

walk-forward:
	$(PYTHON) python/walk_forward.py

scan:
	$(PYTHON) python/parameter_scan.py

correlation:
	$(PYTHON) python/correlation.py

attribution:
	$(PYTHON) python/pnl_attribution.py

pytest:
	pytest python/tests/ -v

pytest-cov:
	pytest python/tests/ -v --cov=python --cov-report=term-missing

analysis:
	$(PYTHON) python/analysis.py

dashboard:
	streamlit run python/app.py

lint:
	ruff check python/ --select E,F,W,I --ignore E501

typecheck:
	mypy python/app_utils.py python/analysis.py \
	     --ignore-missing-imports --strict-optional

fmt:
	ruff format python/

check: lint typecheck

# ── Utility ───────────────────────────────────────────────────────────────────

clean:
	rm -rf $(BUILD_DIR) build_asan
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

help:
	@echo ""
	@echo "  make build           — configure + build C++ (no Python ext)"
	@echo "  make build-python    — configure + build with pybind11 extension"
	@echo "  make test            — run C++ unit tests"
	@echo "  make eval            — run C++ evaluation runner"
	@echo "  make bench           — build + run C++ benchmarks"
	@echo "  make asan            — build with AddressSanitizer + run tests"
	@echo "  make train           — train PPO agent"
	@echo "  make eval-rl         — evaluate PPO vs baselines (Python)"
	@echo "  make stress          — run 4 stress scenarios (100 eps each)"
	@echo "  make stress-fast     — run stress scenarios (20 eps each)"
	@echo "  make regime          — run vol-regime analysis"
	@echo "  make analysis        — run cross-seed analysis"
	@echo "  make dashboard       — launch Streamlit dashboard"
	@echo "  make lint            — ruff linting"
	@echo "  make typecheck       — mypy type checking"
	@echo "  make fmt             — ruff auto-format"
	@echo "  make check           — lint + typecheck"
	@echo "  make clean           — remove build dirs + .pyc files"
	@echo "  make bootstrap       — run bootstrap CI analysis"
	@echo "  make walk-forward    — run walk-forward validation"
	@echo "  make scan            — run parameter grid search"
	@echo "  make correlation     — compute cross-strategy correlation matrix"
	@echo "  make attribution     — run PnL attribution analysis"
	@echo "  make pytest          — run Python unit test suite"
	@echo "  make pytest-cov      — run tests with coverage report"
	@echo ""
