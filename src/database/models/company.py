"""Модель юридичної особи / компанії-учасника (Company)."""

from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.address import Address
    from src.database.models.bid import Bid
    from src.database.models.company_officer import CompanyOfficer
    from src.database.models.contract import Contract


class Company(Base, TimestampMixin):
    """Реляційна модель компанії / підприємства (постачальника/учасника торгів).

    Є ключовим суб'єктом аналізу поведінки та аномальної взаємодії в системі Prozorro.
    """

    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    edrpou: Mapped[str] = mapped_column(
        String(16),
        unique=True,
        nullable=False,
        index=True,
        comment="Єдиний державний реєстр підприємств та організацій України (ЄДРПОУ / РНОКПП для ФОП)",
    )
    name: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        index=True,
        comment="Повне офіційне найменування юридичної особи",
    )
    short_name: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    legal_address_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("addresses.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Посилання на юридичну адресу реєстрації",
    )
    contact_phone: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        index=True,
        comment="Нормалізований контактний телефон учасника (contactPoint.telephone)",
    )
    contact_email: Mapped[Optional[str]] = mapped_column(
        String(256),
        nullable=True,
        index=True,
        comment="Нормалізований контактний email учасника (contactPoint.email)",
    )
    status: Mapped[str] = mapped_column(
        String(64),
        default="active",
        nullable=False,
        comment="Стан реєстрації компанії (active, liquidated, bankruptcy)",
    )

    # Зв'язки
    legal_address: Mapped[Optional["Address"]] = relationship(
        "Address",
        back_populates="companies",
        foreign_keys=[legal_address_id],
    )
    officers: Mapped[List["CompanyOfficer"]] = relationship(
        "CompanyOfficer",
        back_populates="company",
        cascade="all, delete-orphan",
    )
    bids: Mapped[List["Bid"]] = relationship(
        "Bid",
        back_populates="company",
    )
    contracts: Mapped[List["Contract"]] = relationship(
        "Contract",
        back_populates="supplier",
    )

    def __repr__(self) -> str:
        return f"<Company(id={self.id}, edrpou='{self.edrpou}', name='{self.name}')>"
