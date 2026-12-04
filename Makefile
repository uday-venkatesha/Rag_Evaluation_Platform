# One entry point for every common task. Run `make help` to list them.
# The commands are identical locally and in CI, so "works on my machine" == "works in CI".

BACKEND := backend
UV := cd $(BACKEND) && uv run

.PHONY: help install lint format typecheck test test-integration check doctor hooks dataset

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Create the virtualenv and install all deps from the lockfile
	cd $(BACKEND) && uv sync

lint:  ## Check code style and common bugs (does not modify files)
	$(UV) ruff check .
	$(UV) ruff format --check .

format:  ## Auto-fix style issues
	$(UV) ruff check --fix .
	$(UV) ruff format .

typecheck:  ## Static type checking with mypy
	$(UV) mypy src

test:  ## Run unit tests
	$(UV) pytest

test-integration:  ## Run slow tests that need internet/services (e.g. real SQuAD download)
	$(UV) pytest -m integration

check: lint typecheck test  ## Everything CI runs: lint + types + tests

doctor:  ## Startup self-check: loads .env and prints a safe config summary
	$(UV) python -m rag_eval

hooks:  ## Install git pre-commit hooks
	$(UV) pre-commit install

dataset:  ## Download SQuAD and build the evaluation dataset (200 questions, seed 42)
	$(UV) python -m rag_eval.data.squad_loader --num-questions 200 --seed 42
