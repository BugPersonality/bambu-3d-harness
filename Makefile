.PHONY: sync lint typecheck test sync-adapters install-plugin check-instructions sync-studio-types check-studio-types studio-test studio-build check

PLUGIN_INSTALL_DIR ?= $(HOME)/.gemini/config/plugins/3d-harness

sync:
	uv sync --python 3.12

lint:
	uv run ruff check src tests $(wildcard scripts) $(wildcard plugin/hooks)

typecheck:
	uv run mypy src tests scripts plugin/hooks

test:
	uv run pytest

sync-adapters:
	uv run python scripts/sync_adapters.py

install-plugin: sync-adapters
	mkdir -p "$(PLUGIN_INSTALL_DIR)"
	rsync -a --delete --exclude '.DS_Store' --exclude '__pycache__' plugin/ "$(PLUGIN_INSTALL_DIR)/"
	@echo "Installed Antigravity plugin to $(PLUGIN_INSTALL_DIR)"

check-instructions:
	uv run python -m harness.validators.instruction_qa

sync-studio-types:
	uv run python scripts/sync_studio_types.py

check-studio-types:
	uv run python scripts/sync_studio_types.py --check

studio-test:
	pnpm --dir studio test

studio-build:
	@if [ -f studio/package.json ]; then \
		pnpm --dir studio build; \
	else \
		echo "[skip] studio not present yet (Stage M3)"; \
	fi

check: lint typecheck test check-instructions check-studio-types studio-test studio-build
