.PHONY: install sample run test
install:
	pip install -e ".[dev]"
sample:
	python -m demand.make_sample --months 6 --zones 40 --out data/tlc_sample
run:
	python -m demand.pipeline --config config.yaml
test:
	pytest -q
