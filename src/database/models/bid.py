"""Модель тендерної пропозиції (Bid)."""

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Optional
from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company
    from src.database.models.lot import Lot
    from src.database.models.tender import Tender


class Bid(Base, TimestampMixin):
    """Реляційна модель цінової пропозиції учасника торгів (Bid).

    Відображає факт участі компанії у закупівлі або окремому лоті багатолотової закупівлі,
    заявлену ціну, точний час подання та статус дискваліфікації/перемоги.
    Слугує основою для обчислення темпоральних, поведінкових та графових метрик (co-bidding).
    """

    __tablename__ = "bids"
    __table_args__ = (
        Index("ix_bids_tender_company", "tender_id", "company_id"),
        Index("ix_bids_tender_lot_company", "tender_id", "lot_id", "company_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    prozorro_id: Mapped[str] = mapped_column(
        String(128),
        unique=True,
        nullable=False,
        index=True,
        comment="Унікальний ідентифікатор пропозиції в системі Prozorro (UUID ставки або bid_id:lot_id)",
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
        ForeignKey("lots.id", name="fk_bids_lot_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
        comment="Посилання на конкретний лот (NULL для безлотових закупівель)",
    )
    company_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="Посилання на компанію-учасника",
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(15, 2),
        nullable=False,
        comment="Цінова пропозиція учасника",
    )
    currency: Mapped[str] = mapped_column(
        String(3),
        default="UAH",
        nullable=False,
        comment="Валюта пропозиції",
    )
    status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="active",
        index=True,
        comment="Статус пропозиції (active, disqualified, unsuccessful, pending)",
    )
    is_winner: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        index=True,
        comment="Прапорець визнання учасника переможцем закупівлі або лота",
    )
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        comment="Точний час реєстрації пропозиції в системі Prozorro",
    )

    # Зв'язки
    tender: Mapped["Tender"] = relationship("Tender", back_populates="bids")
    lot: Mapped[Optional["Lot"]] = relationship("Lot", back_populates="bids")
    company: Mapped["Company"] = relationship("Company", back_populates="bids")

    def __repr__(self) -> str:
        return (
            f"<Bid(id={self.id}, prozorro_id='{self.prozorro_id}', tender_id={self.tender_id}, "
            f"company_id={self.company_id}, amount={self.amount}, is_winner={self.is_winner})>"
        )
