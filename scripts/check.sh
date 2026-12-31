#!/usr/bin/env bash
# All checks that CI runs on the code.
set -eu
cd "$(dirname "$0")/.."
uv run ruff check
uv run ruff format --check
uv run pytest -q
