.PHONY: install sample run test serve
install:
	pip install -e ".[dev]"
sample:
	python -m fraud.make_sample --rows 300000 --out data/paysim_sample.csv
run:
	python -m fraud.pipeline --config config.yaml
test:
	pytest -q
serve:
	uvicorn fraud.serve:app --port 8000
