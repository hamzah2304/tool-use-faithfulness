.PHONY: install test test-integration generate run audit analyze all smoke clean

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --ignore=tests/test_integration.py

test-integration:
	pytest tests/test_integration.py -v

generate:
	python generate.py

run:
	python run_experiment.py

audit:
	python audit.py

analyze:
	python analyze.py

all: generate run audit analyze

smoke:
	python run_experiment.py --n-per-cell 1 --digit-levels 2,3

clean:
	rm -rf results/traces.json results/audits.json results/*.png
	rm -rf __pycache__ tests/__pycache__ .pytest_cache
