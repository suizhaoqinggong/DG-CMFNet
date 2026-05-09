"""Structured experiment logging protocol."""

from typing import Any, Protocol


class ExperimentLogger(Protocol):
    """Protocol for experiment loggers."""

    def start_run(self, run_name: str, config: dict[str, Any]) -> None:
        ...

    def log_params(self, params: dict[str, Any]) -> None:
        ...

    def log_metrics(self, metrics: dict[str, float | int], step: int | None = None) -> None:
        ...

    def log_histogram(self, name: str, values: Any, step: int | None = None) -> None:
        ...

    def log_figure(self, name: str, figure: Any, step: int | None = None) -> None:
        ...

    def end_run(self) -> None:
        ...


class NullExperimentLogger:
    """No-op logger for when logging is disabled."""

    def start_run(self, run_name: str, config: dict[str, Any]) -> None:
        pass

    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float | int], step: int | None = None) -> None:
        pass

    def log_histogram(self, name: str, values: Any, step: int | None = None) -> None:
        pass

    def log_figure(self, name: str, figure: Any, step: int | None = None) -> None:
        pass

    def end_run(self) -> None:
        pass
