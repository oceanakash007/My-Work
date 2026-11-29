.PHONY: install sample run test serve
install:
	pip install -e ".[dev]"
sample:
	python -m recsys.make_sample --users 20000 --items 3000 --out data/reviews_sample.csv
run:
	python -m recsys.pipeline --config config.yaml
test:
	pytest -q
serve:
	uvicorn recsys.serve:app --port 8000
