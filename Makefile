.PHONY: setup test run quick clean

setup:
	python3 -m venv .venv && ./.venv/bin/pip install -U pip && ./.venv/bin/pip install -r requirements.txt
	@echo "macOS note: LightGBM needs OpenMP -> brew install libomp"

test:
	./.venv/bin/python -m pytest tests/ -q

quick:
	./.venv/bin/python scripts/run_experiments.py --quick

run:
	./.venv/bin/python scripts/run_experiments.py

clean:
	rm -rf data/raw/* data/interim/* data/processed/* reports/results/*
