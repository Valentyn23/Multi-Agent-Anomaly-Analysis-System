"""Модель фізичної/юридичної адреси (Address)."""

from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company
    from src.database.models.procuring_entity import ProcuringEntity


class Address(Base, TimestampMixin):
    """Реляційна модель географічної/юридичної адреси.

    Використовується для визначення кластерів компаній та виявлення фіктивних учасників,
    зареєстрованих за однією адресою масової реєстрації (address clustering).
    """

    __tablename__ = "addresses"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    postal_code: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, index=True)
    country_name: Mapped[str] = mapped_column(String(64), default="Україна", nullable=False)
    region: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    locality: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    street_address: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    full_address: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        index=True,
        comment="Повний нормалізований текстовий рядок адреси для швидкого пошуку збігів",
    )

    # Зв'язки
    companies: Mapped[List["Company"]] = relationship(
        "Company",
        back_populates="legal_address",
        foreign_keys="[Company.legal_address_id]",
    )
    procuring_entities: Mapped[List["ProcuringEntity"]] = relationship(
        "ProcuringEntity",
        back_populates="address",
        foreign_keys="[ProcuringEntity.address_id]",
    )

    def __repr__(self) -> str:
        return f"<Address(id={self.id}, full_address='{self.full_address}')>"
