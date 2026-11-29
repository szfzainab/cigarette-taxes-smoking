.PHONY: install results test all

install:
	pip install -e ".[test]"

results:
	python -m cigtax.analysis

test:
	pytest -q

all: install results test
