# Repository Guidelines

## Project Structure & Module Organization

This is a Python 3.9 training framework for DG-CMFNet and related models. Source code lives under `src/`, with framework infrastructure in `src/framework/`, model definitions in `src/models/`, task logic in `src/tasks/`, and dataset adapters in `src/data_adapters/`. Configuration examples are TOML files in `configs/`. Utility scripts belong in `scripts/`, tests in `tests/`, local datasets in `data/`, and generated training outputs in `runs/`.

## Build, Test, and Development Commands

- `uv sync --extra dev`: install runtime and development dependencies from `pyproject.toml` and `uv.lock`.
- `uv run pytest`: run the test suite.
- `uv run ruff check src tests scripts`: check lint and import ordering.
- `uv run mypy src`: run static type checks using the project mypy settings.
- `uv run framework train --configs configs/experiment.example.toml --model configs/model.simple_net.toml`: run the dummy example training workflow.

## Coding Style & Naming Conventions

Use 4-space indentation and keep code compatible with Python `>=3.9,<3.10`. Prefer typed function signatures for public APIs and small, focused modules that fit the existing registry-driven design. Use `snake_case` for functions, variables, modules, and TOML keys; use `PascalCase` for classes such as models, tasks, metrics, and adapters. Ruff is configured with a 120-character line length, import sorting, and `E`, `F`, `W`, `I` rule families.

## Testing Guidelines

Tests use `pytest` and should be named `test_*.py` with test functions named `test_*`. Add or update tests whenever changing registry behavior, model/task contracts, config loading, metrics, checkpointing, or training flow. Prefer small CPU-safe fixtures and dummy data adapters so tests remain fast and deterministic. Run `uv run pytest` before submitting changes.

## Commit & Pull Request Guidelines

Recent history uses short, descriptive commit subjects such as `Fix UAHL focal term to match paper Eq. 16` and `Python 3.9 compatibility & BraTS GLI dataset support`. Keep commits focused and write subjects in imperative or concise descriptive form. Pull requests should include the motivation, key changes, commands run, linked issues if relevant, and any config or dataset assumptions needed to reproduce results.

## Security & Configuration Tips

Do not commit checkpoints, large datasets, local IDE settings, or generated run outputs. Keep experiment-specific paths and hardware choices in TOML configs rather than hard-coding them in source files.
