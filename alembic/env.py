from logging.config import fileConfig

from sqlalchemy import pool
from alembic import context

from src.config import settings
from src.database.models import Base
from src.database.postgres import get_postgres_engine

# Об'єкт конфігурації Alembic
config = context.config

# Налаштування логування
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Метадані для autogenerate підтримки міграцій
target_metadata = Base.metadata

# Синхронізуємо URL підключення з централізованими налаштуваннями
config.set_main_option("sqlalchemy.url", settings.postgres_dsn)


def run_migrations_offline() -> None:
    """Виконання міграцій в автономному режимі (offline mode)."""
    url = settings.postgres_dsn
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Виконання міграцій в інтерактивному режимі (online mode)."""
    connectable = get_postgres_engine()

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
