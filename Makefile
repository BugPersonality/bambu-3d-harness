.PHONY: sync sync-topopt lint typecheck test sync-adapters check-adapters install-plugin check-instructions sync-studio-types check-studio-types studio-test studio-build restart-mcp check

PLUGIN_INSTALL_DIR ?= $(HOME)/.gemini/config/plugins/3d-harness

sync:
	uv sync --python 3.12

sync-topopt:
	uv sync --python 3.12 --extra topopt

lint:
	uv run ruff check src tests $(wildcard scripts) $(wildcard plugin/hooks)

typecheck:
	uv run mypy src tests scripts plugin/hooks

test:
	HARNESS_PRINTER_MODE=mock uv run pytest -m "not live_bambu and not live_blender and not e2e"

sync-adapters:
	uv run python scripts/sync_adapters.py

check-adapters:
	uv run python scripts/sync_adapters.py --check

install-plugin: sync-adapters
	mkdir -p "$(PLUGIN_INSTALL_DIR)"
	rsync -a --delete --exclude '.DS_Store' --exclude '__pycache__' --exclude '.repo_root' plugin/ "$(PLUGIN_INSTALL_DIR)/"
	printf '%s\n' "$(CURDIR)" > "$(PLUGIN_INSTALL_DIR)/.repo_root"
	@echo "Installed Antigravity plugin to $(PLUGIN_INSTALL_DIR) (linked to $(CURDIR))"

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

restart-mcp:
	@echo "Checking active 3d-harness MCP server processes (read-only; no processes killed):"
	@pgrep -u "$$(id -u)" -fl "harness-mcp|harness\.mcp_server" || echo "  (none currently running)"
	@echo ""
	@echo "To reload updated Python code into harness-mcp:"
	@echo "  - Antigravity: Plugins Manager -> Reload / Restart '3d-harness' MCP server (or restart window)"
	@echo "  - Claude Code: run '/mcp' -> reconnect '3d-harness'"
	@echo "  - Local CLI smoke check: uv run harness-mcp --repo-root \"$(CURDIR)\" --help"

.PHONY: check-e2e
check-e2e: studio-build
	HARNESS_PRINTER_MODE=mock uv run pytest -m "e2e and not live_bambu and not live_blender"

check: lint typecheck test check-instructions check-adapters check-studio-types studio-test studio-build
