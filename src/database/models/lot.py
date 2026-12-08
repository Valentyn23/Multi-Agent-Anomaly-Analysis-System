"""Модель лота багатолотової закупівлі (Lot)."""

from decimal import Decimal
from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import ForeignKey, Index, Integer, Numeric, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.bid import Bid
    from src.database.models.contract import Contract
    from src.database.models.tender import Tender


class Lot(Base, TimestampMixin):
    """Реляційна модель окремого лота закупівлі Prozorro.

    У багатолотових торгах закупівля розділяється на декілька незалежних лотів,
    за кожним з яких подаються окремі цінові пропозиції (bids[].lotValues[]),
    визначаються переможці (awards[].lotID) та укладаються окремі договори.
    """

    __tablename__ = "lots"
    __table_args__ = (
        UniqueConstraint("tender_id", "prozorro_id", name="uq_tender_lot_prozorro_id"),
        Index("ix_lots_tender_prozorro", "tender_id", "prozorro_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    prozorro_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        comment="Унікальний ідентифікатор лота в системі Prozorro (32-символьний UUID)",
    )
    tender_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("tenders.id", name="fk_lots_tender_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Посилання на батьківську закупівлю",
    )
    title: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        comment="Назва або предмет окремого лота",
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Опис умов або предмета лота",
    )
    status: Mapped[str] = mapped_column(
        String(64),
        default="active",
        nullable=False,
        index=True,
        comment="Статус лота (active, complete, unsuccessful, cancelled)",
    )
    expected_value: Mapped[Optional[Decimal]] = mapped_column(
        Numeric(15, 2),
        nullable=True,
        comment="Очікувана вартість закупівлі за цим лотом",
    )
    currency: Mapped[str] = mapped_column(
        String(3),
        default="UAH",
        nullable=False,
        comment="Валюта лота",
    )

    # Зв'язки
    tender: Mapped["Tender"] = relationship("Tender", back_populates="lots")
    bids: Mapped[List["Bid"]] = relationship(
        "Bid",
        back_populates="lot",
        cascade="all, delete-orphan",
    )
    contracts: Mapped[List["Contract"]] = relationship(
        "Contract",
        back_populates="lot",
    )

    def __repr__(self) -> str:
        return (
            f"<Lot(id={self.id}, prozorro_id='{self.prozorro_id}', "
            f"tender_id={self.tender_id}, status='{self.status}')>"
        )
