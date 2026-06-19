# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python 3.9 training framework for DG-CMFNet and related brain tumor segmentation models. Source code lives in `src/`: framework infrastructure is under `src/framework/`, models under `src/models/`, task logic under `src/tasks/`, and dataset adapters under `src/data_adapters/`. TOML experiment and model configs belong in `configs/`, utility entry points in `scripts/`, and tests in `tests/`. Local datasets are expected under `data/`; generated checkpoints, logs, TensorBoard exports, and experiment outputs should remain under `runs/` or other local output folders.

## Build, Test, and Development Commands

- `uv sync --extra dev`: install runtime and development dependencies from `pyproject.toml` and `uv.lock`.
- `uv run pytest`: run the full pytest suite.
- `uv run ruff check src tests scripts`: check lint and import ordering.
- `uv run mypy src`: run static type checks with the project mypy settings.
- `uv run framework train --configs configs/experiment.example.toml --model configs/model.simple_net.toml`: run the example training workflow.

Use focused commands when iterating, for example `uv run pytest tests/test_registry.py`.

## Coding Style & Naming Conventions

Use 4-space indentation and keep code compatible with Python `>=3.9,<3.10`. Prefer typed signatures for public APIs and small modules that fit the existing registry-driven design. Use `snake_case` for functions, variables, modules, and TOML keys; use `PascalCase` for classes such as models, tasks, metrics, and adapters. Ruff is configured for a 120-character line length with `E`, `F`, `W`, and `I` rule families.

## Testing Guidelines

Tests use `pytest`. Name test files `test_*.py` and test functions `test_*`. Add or update tests when changing registry behavior, model/task contracts, config loading, metrics, checkpointing, or training flow. Keep tests CPU-safe, deterministic, and based on small fixtures or dummy adapters whenever possible.

## Commit & Pull Request Guidelines

Recent commits use short, descriptive subjects such as `Add frequency-guided decoder` and `Fix UAHL focal term to match paper Eq. 16`. Keep commits focused. Pull requests should describe the motivation, summarize key changes, list commands run, link related issues when applicable, and note any dataset, config, or hardware assumptions needed to reproduce results.

## Security & Configuration Tips

Do not commit checkpoints, large datasets, IDE settings, or generated run outputs. Keep experiment-specific paths, seeds, devices, and hardware choices in TOML configs rather than hard-coding them in source files.
