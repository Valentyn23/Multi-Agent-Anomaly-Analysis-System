"""Модель зв'язку компанії та фізичної особи (CompanyOfficer)."""

from datetime import date
from typing import TYPE_CHECKING, Optional
from sqlalchemy import Boolean, Date, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company
    from src.database.models.person import Person


class CompanyOfficer(Base, TimestampMixin):
    """Асоціативна сутність зв'язку компанії з фізичною особою.

    Зберігає інформацію про ролі фізичних осіб у структурі власності та управління компанією:
    директор, засновник, кінцевий бенефіціарний власник (UBO), підписант.
    """

    __tablename__ = "company_officers"
    __table_args__ = (
        UniqueConstraint("company_id", "person_id", "role", name="uq_company_person_role"),
        Index("ix_company_officers_role", "role"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    person_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("persons.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="director",
        comment="Роль особи: director, founder, beneficiary, signatory",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
        comment="Ознака актуальності повноважень",
    )
    start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    end_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)

    # Зв'язки
    company: Mapped["Company"] = relationship("Company", back_populates="officers")
    person: Mapped["Person"] = relationship("Person", back_populates="officer_roles")

    def __repr__(self) -> str:
        return (
            f"<CompanyOfficer(id={self.id}, company_id={self.company_id}, "
            f"person_id={self.person_id}, role='{self.role}')>"
        )
