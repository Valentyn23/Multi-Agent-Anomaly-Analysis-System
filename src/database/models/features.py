"""ORM-моделі збереження числових ознак компаній та пар компаній (Етап 6)."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company


class CompanyFeatures(Base, TimestampMixin):
    """Агреговані поведінкові, конкурентні та графові ознаки окремої компанії."""

    __tablename__ = "company_features"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_company_features_company_id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
        comment="Посилання на компанію",
    )

    # Поведінкові ознаки
    total_participations: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Загальна кількість участей компанії в торгах (конкурсах/лотах)",
    )
    total_wins: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Кількість перемог компанії",
    )
    win_rate: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Коефіцієнт перемог (total_wins / total_participations)",
    )
    avg_competitors: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Середня кількість конкурентів у торгах за участі компанії",
    )
    repeat_co_participation_rate: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Частка участей компанії в торгах із тими самими повторюваними партнерами (>=2 разів)",
    )

    # Конкурентна ознака на рівні компанії
    avg_tender_participants: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Середня загальна кількість учасників у закупівлях компанії",
    )

    # Графові ознаки (Neo4j / GDS)
    co_bidding_neighbors_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Кількість унікальних зв'язків компанії з іншими учасниками у графі",
    )
    degree_centrality: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Нормалізований Degree Centrality компанії в графі спільної участі",
    )
    pagerank: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Значення PageRank компанії у зваженому графі спільної участі",
    )

    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        comment="Час останнього розрахунку ознак",
    )

    company: Mapped["Company"] = relationship("Company")

    def __repr__(self) -> str:
        return (
            f"<CompanyFeatures(company_id={self.company_id}, participations={self.total_participations}, "
            f"wins={self.total_wins}, pagerank={self.pagerank:.4f})>"
        )


class CompanyPairFeatures(Base, TimestampMixin):
    """Конкурентні та графові ознаки релевантної пари компаній (company_a_id < company_b_id)."""

    __tablename__ = "company_pair_features"
    __table_args__ = (
        UniqueConstraint("company_a_id", "company_b_id", name="uq_company_pair_features_pair"),
        CheckConstraint("company_a_id < company_b_id", name="ck_company_pair_order"),
        Index("ix_company_pair_co_count", "co_participation_count"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    company_a_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_pair_features_company_a_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    company_b_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_pair_features_company_b_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Конкурентні ознаки пари
    co_participation_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Кількість спільних участей двох компаній у торгах",
    )
    co_participation_rate: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Нормалізована частота спільної участі пари (індекс Жаккара)",
    )
    avg_shared_participants: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Середня кількість учасників у закупівлях, де пара зустрічалася разом",
    )
    avg_bid_price_diff_pct: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Середня відносна різниця цінових пропозицій пари у спільних торгах (%)",
    )
    win_share_a_in_shared: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Частка перемог компанії A у спільних з B закупівлях",
    )
    win_share_b_in_shared: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Частка перемог компанії B у спільних з A закупівлях",
    )

    # Графова ознака пари
    common_neighbors_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Кількість спільних сусідів двох компаній у графі учасників",
    )
    shared_contact_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
        comment="Кількість спільних нормалізованих контактів (телефон/email) пари компаній",
    )
    sync_bid_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
        comment="Кількість спільних лотів/тендерів із поданням ставок у межах <= 15 хв",
    )

    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        comment="Час останнього розрахунку ознак",
    )

    company_a: Mapped["Company"] = relationship("Company", foreign_keys=[company_a_id])
    company_b: Mapped["Company"] = relationship("Company", foreign_keys=[company_b_id])

    def __repr__(self) -> str:
        return (
            f"<CompanyPairFeatures(a={self.company_a_id}, b={self.company_b_id}, "
            f"co_count={self.co_participation_count}, diff_pct={self.avg_bid_price_diff_pct:.2f})>"
        )
