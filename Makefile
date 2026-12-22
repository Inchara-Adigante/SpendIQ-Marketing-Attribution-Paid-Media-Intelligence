PY ?= python

.PHONY: all data run robustness test clean

all:            ## generate data and run the full pipeline
	$(PY) -m spendiq.pipeline

data:           ## regenerate synthetic raw data only
	$(PY) -m spendiq.generate_data

run:            ## rerun the pipeline on existing raw data
	$(PY) -m spendiq.pipeline --skip-generate

robustness:     ## Monte Carlo study: rerun the whole simulation under 50 seeds (~4 min)
	$(PY) -m spendiq.robustness --seeds 50

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/ output/ .pytest_cache
