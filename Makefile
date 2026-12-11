.PHONY: install test lint demo history backtest plan

install:
	pip install -e ".[dev,tracking]"

test:
	pytest

lint:
	ruff check src tests

demo:            ## runs the whole pipeline on simulated data, no network needed
	fpl demo

history:         ## downloads past seasons from the vaastav archive
	fpl history

backtest:
	fpl backtest --test-season 2025-26

plan:            ## needs FPL_ENTRY_ID in .env
	fpl plan
