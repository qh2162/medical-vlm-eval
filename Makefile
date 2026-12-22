.PHONY: test lint reproduce

test:
	pytest -q
	python tests/test_smoke.py

lint:
	ruff check vlm_eval tests scripts

reproduce:
	python scripts/reproduce.py
