# ZebraID — Enterprise Development & Deployment Automation

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
UVICORN ?= .venv/bin/uvicorn

.PHONY: help install test run stop seed clean

help:
	@echo "ZebraID Development Commands:"
	@echo "  make test    - Run automated test suite"
	@echo "  make run     - Start federated demo environment (:8000, :8001, :8002)"
	@echo "  make stop    - Stop all running ZebraID processes"
	@echo "  make seed    - Populate gallery reference database"
	@echo "  make clean   - Clean caches, temporary test artifacts, and build files"

test:
	$(PYTEST) -v

run:
	$(PYTHON) scripts/start_demo.py

stop:
	$(PYTHON) scripts/stop_demo.py

seed:
	$(PYTHON) scripts/seed_demo_gallery.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".DS_Store" -delete 2>/dev/null || true
	rm -rf .pytest_cache .tmp demo_data/enrolled/* 2>/dev/null || true
	@echo "✓ Workspace cleaned."
