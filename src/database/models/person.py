"""Модель фізичної особи (Person) — керівники, засновники, бенефіціари."""

from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company_officer import CompanyOfficer


class Person(Base, TimestampMixin):
    """Реляційна модель фізичної особи.

    Дозволяє відстежувати пов'язаних осіб, керівників та бенефіціарів (UBO)
    для виявлення афілійованих учасників торгів (affiliated bidding cartel detection).
    """

    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(
        String(256),
        nullable=False,
        index=True,
        comment="Повне ім'я особи (ПІБ)",
    )
    tax_id: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        index=True,
        comment="Податковий номер (РНОКПП/ІПН) особи за наявності",
    )

    # Зв'язки
    officer_roles: Mapped[List["CompanyOfficer"]] = relationship(
        "CompanyOfficer",
        back_populates="person",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Person(id={self.id}, full_name='{self.full_name}', tax_id='{self.tax_id}')>"
