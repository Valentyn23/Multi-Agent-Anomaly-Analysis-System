"""Модель укладеного договору (Contract)."""

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Optional
from sqlalchemy import DateTime, ForeignKey, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company
    from src.database.models.lot import Lot
    from src.database.models.procuring_entity import ProcuringEntity
    from src.database.models.tender import Tender


class Contract(Base, TimestampMixin):
    """Реляційна модель укладеного договору про закупівлю (Contract).

    Фіксує фінальний результат тендерної процедури: переможця, суму підписаного
    договору, дату укладення та терміни виконання.
    """

    __tablename__ = "contracts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    prozorro_id: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
        comment="Унікальний ідентифікатор договору в Prozorro (наприклад, UA-2024-02-15-001234-a-1)",
    )
    contract_number: Mapped[Optional[str]] = mapped_column(
        String(128),
        nullable=True,
        comment="Внутрішній номер договору сторін",
    )
    tender_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("tenders.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Посилання на закупівлю",
    )
    lot_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("lots.id", name="fk_contracts_lot_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Посилання на відповідний лот (NULL для безлотових закупівель)",
    )
    supplier_company_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="Посилання на компанію-постачальника (переможця)",
    )
    procuring_entity_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("procuring_entities.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="Посилання на замовника торгів",
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(15, 2),
        nullable=False,
        comment="Сума укладеного договору",
    )
    currency: Mapped[str] = mapped_column(
        String(3),
        default="UAH",
        nullable=False,
        comment="Валюта договору",
    )
    status: Mapped[str] = mapped_column(
        String(64),
        default="active",
        nullable=False,
        index=True,
        comment="Статус дії договору (active, terminated, pending, cancelled)",
    )
    date_signed: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
        comment="Дата та час підписання договору",
    )
    date_start: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Початок строку дії договору",
    )
    date_end: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Завершення строку дії договору",
    )

    # Зв'язки
    tender: Mapped["Tender"] = relationship("Tender", back_populates="contracts")
    lot: Mapped[Optional["Lot"]] = relationship("Lot", back_populates="contracts")
    supplier: Mapped["Company"] = relationship("Company", back_populates="contracts")
    procuring_entity: Mapped["ProcuringEntity"] = relationship("ProcuringEntity", back_populates="contracts")

    def __repr__(self) -> str:
        return (
            f"<Contract(id={self.id}, prozorro_id='{self.prozorro_id}', "
            f"supplier_id={self.supplier_company_id}, amount={self.amount})>"
        )
