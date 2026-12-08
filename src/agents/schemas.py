"""Типізовані Pydantic-схеми мультиагентної системи (Етап 8)."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.anomaly_detection.schemas import DetectionStatus, EntityType

AgentStatus = Literal["pending", "running", "completed", "insufficient_data", "failed"]
OverallRunStatus = Literal["completed", "partial", "insufficient_data", "failed"]
RiskLevel = Literal["low", "medium", "high", "insufficient_data"]


class AgentExecutionReport(BaseModel):
    """Звіт про виконання одного агента в межах запуску Mesa."""

    agent_name: str
    agent_role: Literal["analytical", "fusion"]
    status: AgentStatus = "pending"
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    total_entities: int = 0
    valid_entities: int = 0
    anomalies_count: int = 0
    message: str = ""
    error_message: Optional[str] = None


class FusionEntityResult(BaseModel):
    """Узгоджений підсумковий результат `FusionAgent` по компанії або парі компаній."""

    entity_type: EntityType
    entity_id: Optional[int] = None
    company_a_id: Optional[int] = None
    company_b_id: Optional[int] = None
    fusion_score: float = 0.0
    risk_level: RiskLevel = "insufficient_data"
    is_anomaly: bool = False
    status: DetectionStatus = "insufficient_data"
    agents_available: int = 0
    agents_flagged: int = 0
    agents_insufficient: int = 0
    agreement_ratio: float = 0.0
    normalized_scores: Dict[str, float] = Field(default_factory=dict)
    agent_statuses: Dict[str, str] = Field(default_factory=dict)
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ConsensusRequest(BaseModel):
    """Запит FusionAgent на додаткову перевірку суперечливого об'єкта."""

    entity_type: EntityType
    entity_id: Optional[int] = None
    company_a_id: Optional[int] = None
    company_b_id: Optional[int] = None
    round_number: int = 1
    trigger_reason: str
    target_agents: List[str]
    initial_scores: Dict[str, float] = Field(default_factory=dict)


class ConsensusEventRecord(BaseModel):
    """Зафіксована подія консенсусу та результати повторної перевірки."""

    entity_type: EntityType
    entity_id: Optional[int] = None
    company_a_id: Optional[int] = None
    company_b_id: Optional[int] = None
    round_number: int = 1
    trigger_reason: str
    target_agents: List[str]
    initial_scores: Dict[str, float] = Field(default_factory=dict)
    reverified_scores: Dict[str, float] = Field(default_factory=dict)
    resolved_status: str = "reverified"


class ReputationUpdateRecord(BaseModel):
    """Запис про зміну репутації (trust_score) та адаптивної ваги агента."""

    agent_name: str
    anomaly_type: Optional[str] = None
    previous_trust_score: float
    new_trust_score: float
    previous_weight: float
    new_weight: float
    feedback_source: str
    reason: str
    created_at: datetime


class MultiAgentRunResult(BaseModel):
    """Підсумковий результат запуску мультиагентної системи на базі Mesa."""

    run_uuid: str
    analysis_run_id: Optional[int] = None
    status: OverallRunStatus
    activation_order: List[str] = Field(default_factory=list)
    agent_reports: Dict[str, AgentExecutionReport] = Field(default_factory=dict)
    fusion_results: List[FusionEntityResult] = Field(default_factory=list)
    consensus_events: List[ConsensusEventRecord] = Field(default_factory=list)
    reverification_count: int = 0
    agent_trust_scores: Dict[str, float] = Field(default_factory=dict)
    adaptive_weights: Dict[str, float] = Field(default_factory=dict)
    total_entities_analyzed: int = 0
    total_anomalies_detected: int = 0
    started_at: datetime
    finished_at: datetime
