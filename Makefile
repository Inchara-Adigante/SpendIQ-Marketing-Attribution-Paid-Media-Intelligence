PY ?= python

.PHONY: all data run test clean

all:            ## generate data and run the full pipeline
	$(PY) -m spendiq.pipeline

data:           ## regenerate synthetic raw data only
	$(PY) -m spendiq.generate_data

run:            ## rerun the pipeline on existing raw data
	$(PY) -m spendiq.pipeline --skip-generate

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/ output/ .pytest_cache
