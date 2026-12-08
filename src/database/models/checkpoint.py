"""Модель контрольної точки збору даних (CollectorCheckpoint)."""

from datetime import datetime
from typing import Optional
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.database.models.base import Base, TimestampMixin


class CollectorCheckpoint(Base, TimestampMixin):
    """Реляційна модель для збереження стану та курсору збору даних Prozorro.

    Забезпечує можливість безпечного зупинення та відновлення збору (Checkpoint / Resume)
    без дублювання та втрати даних після переривань або збоїв.
    """

    __tablename__ = "collector_checkpoints"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    collector_name: Mapped[str] = mapped_column(
        String(128),
        unique=True,
        nullable=False,
        index=True,
        comment="Унікальне системне ім'я процесу збору (наприклад, prozorro_tenders_feed)",
    )
    offset_token: Mapped[Optional[str]] = mapped_column(
        String(256),
        nullable=True,
        comment="Останній підтверджений continuation token (next_page.offset) з Prozorro API",
    )
    last_date_modified: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Часова мітка dateModified останньої успішно обробленої закупівлі",
    )
    last_tender_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment="Внутрішній UUID останньої обробленої закупівлі",
    )
    total_collected: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Загальна кількість успішно оброблених закупівель у поточному конвеєрі",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        default="idle",
        nullable=False,
        comment="Поточний стан процесу (idle, running, paused, completed, error)",
    )
    last_error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Повідомлення про останню критичну помилку (для діагностики)",
    )

    def __repr__(self) -> str:
        return (
            f"<CollectorCheckpoint(name='{self.collector_name}', "
            f"offset='{self.offset_token}', total={self.total_collected}, status='{self.status}')>"
        )
