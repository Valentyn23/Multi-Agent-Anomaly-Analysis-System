"""Пакет локального графічного інтерфейсу на базі Plotly Dash (Етап 10)."""

from typing import Any

from src.dashboard.data_service import DashboardDataService


def __getattr__(name: str) -> Any:
    # Лінивий імпорт app запобігає RuntimeWarning при запуску `python -m src.dashboard.app`
    if name in ("create_app", "run_dashboard"):
        from src.dashboard import app as dashboard_app

        return getattr(dashboard_app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DashboardDataService",
    "create_app",
    "run_dashboard",
]
