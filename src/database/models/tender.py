"""Модель закупівлі / тендера (Tender)."""

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.bid import Bid
    from src.database.models.contract import Contract
    from src.database.models.lot import Lot
    from src.database.models.procuring_entity import ProcuringEntity


class Tender(Base, TimestampMixin):
    """Реляційна модель публічної закупівлі (тендера) Prozorro.

    Зберігає інформацію про предмет закупівлі, очікувану вартість, часові рамки
    та статус процедури. Виступає центральним вузлом взаємодії замовників та учасників.
    """

    __tablename__ = "tenders"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    prozorro_id: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
        comment="Офіційний публічний ідентифікатор Prozorro (наприклад, UA-2024-02-15-001234-a)",
    )
    prozorro_uuid: Mapped[Optional[str]] = mapped_column(
        String(64),
        unique=True,
        nullable=True,
        index=True,
        comment="Внутрішній 32-символьний UUID закупівлі у API OpenProcurement (data.id)",
    )
    title: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        comment="Назва закупівлі / предмет закупівлі",
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Розширений опис предмета закупівлі",
    )
    status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        comment="Статус процедури (active.tendering, active.qualification, complete, unsuccessful, cancelled)",
    )
    procurement_method: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        index=True,
        comment="Метод закупівлі (open, selective, limited)",
    )
    tender_type: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment="Тип закупівлі (belowThreshold, aboveThresholdUA, aboveThresholdEU, reporting)",
    )
    expected_value: Mapped[Decimal] = mapped_column(
        Numeric(15, 2),
        nullable=False,
        comment="Очікувана вартість закупівлі",
    )
    currency: Mapped[str] = mapped_column(
        String(3),
        default="UAH",
        nullable=False,
        comment="Валюта закупівлі (за замовчуванням UAH)",
    )
    cpv_code: Mapped[Optional[str]] = mapped_column(
        String(16),
        nullable=True,
        index=True,
        comment="Код основного предмета закупівлі за ДК 021:2015 (CPV)",
    )
    cpv_name: Mapped[Optional[str]] = mapped_column(
        String(256),
        nullable=True,
        comment="Найменування коду за ДК 021:2015",
    )
    date_created: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        comment="Дата оприлюднення тендера в Prozorro",
    )
    date_modified: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Дата останньої модифікації тендера в Prozorro",
    )
    tender_start_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Початок періоду подання пропозицій",
    )
    tender_end_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Кінцевий термін подання тендерних пропозицій",
    )
    procuring_entity_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("procuring_entities.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="Посилання на замовника торгів",
    )
    raw_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Повний сирий JSON payload закупівлі з Prozorro API для аудиту та повторної обробки",
    )

    # Зв'язки
    procuring_entity: Mapped["ProcuringEntity"] = relationship(
        "ProcuringEntity",
        back_populates="tenders",
    )
    lots: Mapped[List["Lot"]] = relationship(
        "Lot",
        back_populates="tender",
        cascade="all, delete-orphan",
    )
    bids: Mapped[List["Bid"]] = relationship(
        "Bid",
        back_populates="tender",
        cascade="all, delete-orphan",
    )
    contracts: Mapped[List["Contract"]] = relationship(
        "Contract",
        back_populates="tender",
    )

    def __repr__(self) -> str:
        return f"<Tender(id={self.id}, prozorro_id='{self.prozorro_id}', status='{self.status}')>"
