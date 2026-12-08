"""Точка входу локального графічного вебдашборду на базі Plotly Dash (Етап 10)."""

import argparse
from typing import Optional

from dash import Dash
import dash_bootstrap_components as dbc

from src.dashboard.callbacks import register_callbacks
from src.dashboard.data_service import DashboardDataService
from src.dashboard.layout import create_dashboard_layout


def create_app(service: Optional[DashboardDataService] = None) -> Dash:
    """Створює та налаштовує екземпляр `Dash`-додатка з усіма callback-обробниками."""
    data_service = service or DashboardDataService()
    app = Dash(
        __name__,
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        title="Prozorro Anomaly Monitor — Mesa 3.5.4",
        suppress_callback_exceptions=True,
    )
    app.layout = create_dashboard_layout()
    register_callbacks(app, data_service)
    return app


def run_dashboard(
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
) -> None:
    """Запускає локальний вебсервер Plotly Dash."""
    app = create_app()
    app.run(host=host, port=port, debug=debug)


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальний вебдашборд Prozorro Anomaly Monitor (Plotly Dash)")
    parser.add_argument("--host", default="127.0.0.1", help="Хост прослуховування (за замовчуванням 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Порт вебсервера (за замовчуванням 8050)")
    parser.add_argument("--debug", action="store_true", help="Увімкнути debug-режим Dash")
    args = parser.parse_args()
    run_dashboard(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
