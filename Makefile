.PHONY: sync lint typecheck test check-instructions studio-build check

sync:
	uv sync --python 3.12

lint:
	uv run ruff check src tests $(wildcard scripts)

typecheck:
	uv run mypy src tests

test:
	uv run pytest

check-instructions:
	@if [ -f src/harness/validators/instruction_qa.py ]; then \
		uv run python -m harness.validators.instruction_qa; \
	else \
		echo "[skip] instruction_qa not present yet (Stage M4)"; \
	fi

studio-build:
	@if [ -f studio/package.json ]; then \
		pnpm --dir studio build; \
	else \
		echo "[skip] studio not present yet (Stage M3)"; \
	fi

check: lint typecheck test check-instructions studio-build
