"""Модель замовника торгів (ProcuringEntity)."""

from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.address import Address
    from src.database.models.contract import Contract
    from src.database.models.tender import Tender


class ProcuringEntity(Base, TimestampMixin):
    """Реляційна модель замовника публічних торгів / державної організації."""

    __tablename__ = "procuring_entities"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    edrpou: Mapped[str] = mapped_column(
        String(16),
        unique=True,
        nullable=False,
        index=True,
        comment="Код ЄДРПОУ органу або підприємства замовника",
    )
    name: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        index=True,
        comment="Офіційне найменування замовника торгів",
    )
    kind: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment="Категорія замовника (general, special, defense, other)",
    )
    address_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("addresses.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Посилання на адресу місцезнаходження замовника",
    )

    # Зв'язки
    address: Mapped[Optional["Address"]] = relationship(
        "Address",
        back_populates="procuring_entities",
        foreign_keys=[address_id],
    )
    tenders: Mapped[List["Tender"]] = relationship(
        "Tender",
        back_populates="procuring_entity",
    )
    contracts: Mapped[List["Contract"]] = relationship(
        "Contract",
        back_populates="procuring_entity",
    )

    def __repr__(self) -> str:
        return f"<ProcuringEntity(id={self.id}, edrpou='{self.edrpou}', name='{self.name}')>"
