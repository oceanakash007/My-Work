.PHONY: install sample run test
install:
	pip install -e ".[dev]"
sample:
	python -m forecast.make_sample --items 200 --days 800 --out data/m5_sample
run:
	python -m forecast.pipeline --config config.yaml
test:
	pytest -q
