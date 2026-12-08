"""ORM-моделі збереження запусків та результатів виявлення аномалій (Етап 7)."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from src.database.models.company import Company
    from src.database.models.features import CompanyPairFeatures


class AnalysisRun(Base, TimestampMixin):
    """Запис про окремий запуск конвеєра або детектора виявлення аномалій."""

    __tablename__ = "analysis_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_uuid: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
        comment="Унікальний UUID запуску аналізу",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        default="completed",
        nullable=False,
        comment="Статус запуску (completed, insufficient_data, partial, failed)",
    )
    execution_mode: Mapped[str] = mapped_column(
        String(32),
        default="standard",
        server_default="standard",
        nullable=False,
        comment="Режим запуску: individual, static_ensemble, adaptive_mesa або standard",
    )
    sub_mode: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment="Підрежим (наприклад isolation_forest, averaging, voting, adaptive_consensus)",
    )
    detectors_executed: Mapped[List[str]] = mapped_column(
        JSON,
        nullable=False,
        comment="Список детекторів, запущених у межах цього аналізу",
    )
    total_entities_analyzed: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Кількість проаналізованих записів сутностей",
    )
    total_anomalies_detected: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Загальна кількість виявлених аномальних індикаторів",
    )
    reverification_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
        comment="Кількість виконаних повторних перевірок у межах консенсусу",
    )
    failed_agents_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
        comment="Кількість відмов (failed) окремих агентів або детекторів",
    )
    runtime_seconds: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="Час виконання запуску в секундах",
    )
    notes: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Короткий підсумок або діагностичні примітки щодо запуску",
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        comment="Час початку аналізу",
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Час завершення аналізу",
    )

    detections: Mapped[List["AnomalyDetection"]] = relationship(
        "AnomalyDetection",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
    )
    reputation_events: Mapped[List["AgentReputationHistory"]] = relationship(
        "AgentReputationHistory",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
    )
    consensus_events: Mapped[List["ConsensusEvent"]] = relationship(
        "ConsensusEvent",
        back_populates="analysis_run",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return (
            f"<AnalysisRun(id={self.id}, run_uuid='{self.run_uuid}', status='{self.status}', "
            f"anomalies={self.total_anomalies_detected})>"
        )


class AnomalyDetection(Base):
    """Уніфікований запис результату роботи детектора аномалій по компанії або парі компаній."""

    __tablename__ = "anomaly_detections"
    __table_args__ = (
        CheckConstraint("entity_type IN ('company', 'company_pair')", name="ck_anomaly_entity_type"),
        CheckConstraint("status IN ('success', 'insufficient_data', 'error')", name="ck_anomaly_status"),
        Index("ix_anomaly_run_detector", "analysis_run_id", "detector_name"),
        Index("ix_anomaly_entity_flag", "entity_type", "is_anomaly"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", name="fk_anomaly_detections_run_id", ondelete="CASCADE"),
        nullable=False,
        comment="Посилання на запуск аналізу",
    )
    entity_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        comment="Тип сутності: company або company_pair",
    )
    company_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_anomaly_detections_company_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
        comment="Ідентифікатор компанії (для entity_type='company')",
    )
    company_pair_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("company_pair_features.id", name="fk_anomaly_detections_pair_id", ondelete="SET NULL"),
        nullable=True,
        comment="Посилання на запис пари в company_pair_features (опційно)",
    )
    company_a_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_anomaly_detections_company_a_id", ondelete="CASCADE"),
        nullable=True,
        comment="Перша компанія пари (для entity_type='company_pair')",
    )
    company_b_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_anomaly_detections_company_b_id", ondelete="CASCADE"),
        nullable=True,
        comment="Друга компанія пари (для entity_type='company_pair')",
    )
    detector_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="Назва алгоритму (isolation_forest, statistical_zscore, graph_detector)",
    )
    anomaly_score: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        nullable=False,
        comment="Нормалізована/узгоджена числова оцінка аномальності (більше = сильніше відхилення)",
    )
    is_anomaly: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        comment="Прапорець перевищення порога аномальності",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        default="success",
        nullable=False,
        comment="Статус оцінювання: success, insufficient_data або error",
    )
    reason: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Текстове пояснення результату або причини спрацювання індикаторів",
    )
    details: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Деталі: використані ознаки, спрацьовані правила, Z-scores тощо",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        comment="Час створення запису результату",
    )

    analysis_run: Mapped["AnalysisRun"] = relationship("AnalysisRun", back_populates="detections")
    company: Mapped[Optional["Company"]] = relationship("Company", foreign_keys=[company_id])
    company_pair: Mapped[Optional["CompanyPairFeatures"]] = relationship("CompanyPairFeatures")
    company_a: Mapped[Optional["Company"]] = relationship("Company", foreign_keys=[company_a_id])
    company_b: Mapped[Optional["Company"]] = relationship("Company", foreign_keys=[company_b_id])

    def __repr__(self) -> str:
        return (
            f"<AnomalyDetection(id={self.id}, detector='{self.detector_name}', "
            f"entity_type='{self.entity_type}', score={self.anomaly_score:.4f}, "
            f"is_anomaly={self.is_anomaly}, status='{self.status}')>"
        )


class AgentReputationHistory(Base):
    """Історія змін динамічної репутації (`trust_score`) та адаптивних ваг агентів."""

    __tablename__ = "agent_reputation_history"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    analysis_run_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", name="fk_rep_history_run_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    anomaly_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    previous_trust_score: Mapped[float] = mapped_column(Float, nullable=False)
    new_trust_score: Mapped[float] = mapped_column(Float, nullable=False)
    previous_weight: Mapped[float] = mapped_column(Float, nullable=False)
    new_weight: Mapped[float] = mapped_column(Float, nullable=False)
    feedback_source: Mapped[str] = mapped_column(String(128), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis_run: Mapped[Optional["AnalysisRun"]] = relationship("AnalysisRun", back_populates="reputation_events")


class ConsensusEvent(Base):
    """Журнал подій колективного консенсусу та повторних перевірок у системі Mesa."""

    __tablename__ = "consensus_events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("analysis_runs.id", name="fk_consensus_events_run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    company_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_consensus_company_id", ondelete="CASCADE"),
        nullable=True,
    )
    company_a_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_consensus_company_a_id", ondelete="CASCADE"),
        nullable=True,
    )
    company_b_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("companies.id", name="fk_consensus_company_b_id", ondelete="CASCADE"),
        nullable=True,
    )
    round_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    trigger_reason: Mapped[str] = mapped_column(Text, nullable=False)
    target_agents: Mapped[List[str]] = mapped_column(JSON, nullable=False)
    initial_scores: Mapped[Dict[str, float]] = mapped_column(JSON, nullable=False)
    reverified_scores: Mapped[Dict[str, float]] = mapped_column(JSON, nullable=False)
    resolved_status: Mapped[str] = mapped_column(String(32), default="reverified", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis_run: Mapped["AnalysisRun"] = relationship("AnalysisRun", back_populates="consensus_events")
