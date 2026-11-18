"""Базовий декларативний клас та спільні міксини для моделей SQLAlchemy 2.x."""

from datetime import datetime, timezone
from sqlalchemy import DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Базовий клас для всіх ORM-моделей реляційної схеми PostgreSQL."""
    pass


class TimestampMixin:
    """Міксин для автоматичного відстеження часу створення та оновлення записів."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        comment="Час створення запису в системі",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        comment="Час останнього оновлення запису",
    )
