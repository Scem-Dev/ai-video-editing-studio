.PHONY: check setup dev test smoke clean

check:
	python scripts/check_deps.py

setup:
	cd backend && uv sync
	cd frontend && npm install

dev:
	powershell -ExecutionPolicy Bypass -File scripts/dev.ps1

test:
	cd backend && uv run pytest -v

smoke:
	python scripts/smoke_test.py
