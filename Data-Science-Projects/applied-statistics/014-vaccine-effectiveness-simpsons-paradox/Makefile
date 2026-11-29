.PHONY: install run test paper all
install:
	pip install -e ../core -e ".[dev]"
run:
	python -m p014.pipeline --config config.yaml
test:
	pytest -q
paper:
	python -c "from dsr.paper import build; print(build('.'))"
all: run test paper
