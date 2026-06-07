.PHONY: help install install-dev generate index query agent eval test lint serve docker-build docker-up clean demo

PY ?= python
export PYTHONPATH := src

help:
	@echo "Sentinel-RAG — common targets"
	@echo "  make install       install runtime deps (offline stack)"
	@echo "  make install-dev   install runtime + dev (pytest, ruff)"
	@echo "  make demo          generate data, build index, run eval (one shot)"
	@echo "  make generate      write the synthetic event corpus"
	@echo "  make eval          run the evaluation harness -> data/eval/results.md"
	@echo "  make test          run the test suite"
	@echo "  make serve         launch the FastAPI service on :8000"
	@echo "  make docker-build  build the container image"

install:
	$(PY) -m pip install -r requirements.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

generate:
	$(PY) -m sentinel.cli generate

index:
	$(PY) -m sentinel.cli info

query:
	$(PY) -m sentinel.cli query "$(Q)"

agent:
	$(PY) -m sentinel.cli agent --trace "$(Q)"

eval:
	$(PY) -m sentinel.cli eval

demo: generate
	$(PY) -m sentinel.cli info
	$(PY) -m sentinel.cli eval

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

serve:
	$(PY) -m sentinel.cli serve

docker-build:
	docker build -t sentinel-rag .

docker-up:
	docker compose up --build

clean:
	rm -rf data/events data/index data/eval/results.json data/eval/results.md .qdrant
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
