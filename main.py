"""Головна точка входу мультиагентної системи аналізу аномалій.

Виконує завантаження конфігурації та комплексну діагностику доступності
всіх базових сервісів збереження даних (PostgreSQL, Neo4j, Redis).
"""

import argparse
import sys

from src.config import settings
from src.database import check_data_services_health, close_all_database_connections


def main() -> int:
    """Виконує запуск діагностики або локального дашборду Plotly Dash (`--dashboard`)."""
    parser = argparse.ArgumentParser(description=settings.APP_NAME)
    parser.add_argument("--dashboard", action="store_true", help="Запустити локальний графічний інтерфейс Plotly Dash")
    parser.add_argument("--host", default="127.0.0.1", help="Хост дашборду (за замовчуванням 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Порт дашборду (за замовчуванням 8050)")
    args, _ = parser.parse_known_args()

    if args.dashboard:
        from src.dashboard.app import run_dashboard

        run_dashboard(host=args.host, port=args.port, debug=False)
        return 0

    print("=" * 70)
    print(f" {settings.APP_NAME}")
    print("=" * 70)
    print("Конфігурація: OK\n")

    print("Стан сервісів збереження даних:")
    health = check_data_services_health()

    for name, srv in health.services.items():
        if srv.is_available:
            print(f"  {name:<12}: OK ({srv.latency_ms:.2f} мс)")
        else:
            print(f"  {name:<12}: ПОМИЛКА -> {srv.details}")

    print()
    if health.all_available:
        print("Усі сервіси збереження даних доступні.")
        exit_code = 0
    else:
        print("УВАГА: Деякі сервіси збереження даних недоступні!")
        exit_code = 1

    print("=" * 70)
    close_all_database_connections()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
