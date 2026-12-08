"""Спільний контекст виконання мультиагентного аналізу (`AnalysisContext`)."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import uuid4

from src.agents.config import MultiAgentConfig
from src.agents.reputation import AgentReputationRegistry
from src.agents.schemas import (
    AgentExecutionReport,
    ConsensusEventRecord,
    ConsensusRequest,
    FusionEntityResult,
)
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult


@dataclass
class AnalysisContext:
    """Контекст одного запуску аналізу, доступний усім агентам моделі Mesa.

    Кожен аналітичний агент читає вхідні ознаки і записує результати виключно
    у власний запис `agent_results[agent_name]`, не змінюючи результати інших агентів.
    """

    company_features: List[CompanyFeatureRecord]
    pair_features: List[PairFeatureRecord]
    train_company_features: Optional[List[CompanyFeatureRecord]] = None
    config: MultiAgentConfig = field(default_factory=MultiAgentConfig)
    detection_config: AnomalyDetectionConfig = field(default_factory=AnomalyDetectionConfig)
    reputation_registry: Optional[AgentReputationRegistry] = None
    run_uuid: str = field(default_factory=lambda: uuid4().hex)
    analysis_run_id: Optional[int] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: Optional[datetime] = None

    agent_results: Dict[str, List[AnomalyDetectionResult]] = field(default_factory=dict)
    agent_reports: Dict[str, AgentExecutionReport] = field(default_factory=dict)
    reverification_results: Dict[int, Dict[str, List[AnomalyDetectionResult]]] = field(default_factory=dict)
    pending_reverification_requests: List[ConsensusRequest] = field(default_factory=list)
    consensus_events: List[ConsensusEventRecord] = field(default_factory=list)
    reverification_round: int = 0
    fusion_results: List[FusionEntityResult] = field(default_factory=list)
    activation_order: List[str] = field(default_factory=list)
