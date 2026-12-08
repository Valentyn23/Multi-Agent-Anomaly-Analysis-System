"""Уніфіковані Pydantic-схеми результатів виявлення аномалій (Етап 7)."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

EntityType = Literal["company", "company_pair"]
DetectionStatus = Literal["success", "insufficient_data", "error"]


class AnomalyDetectionResult(BaseModel):
    """Уніфікований результат оцінювання однієї сутності (компанії чи пари) одним детектором."""

    entity_type: EntityType
    entity_id: Optional[int] = Field(
        default=None,
        description="company_id для entity_type='company' або company_pair_id для 'company_pair'",
    )
    company_a_id: Optional[int] = Field(
        default=None,
        description="Перша компанія пари (для entity_type='company_pair')",
    )
    company_b_id: Optional[int] = Field(
        default=None,
        description="Друга компанія пари (для entity_type='company_pair')",
    )
    detector_name: str
    anomaly_score: float = Field(
        default=0.0,
        description="Узгоджена числова оцінка аномальності: більше значення означає сильніше відхилення",
    )
    is_anomaly: bool = False
    status: DetectionStatus = "success"
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DetectorRunSummary(BaseModel):
    """Зведений результат роботи одного окремого детектора."""

    detector_name: str
    status: DetectionStatus
    total_entities: int
    valid_entities: int
    anomalies_count: int
    message: str
    results: List[AnomalyDetectionResult] = Field(default_factory=list)


class PipelineRunResult(BaseModel):
    """Підсумковий результат запуску конвеєра виявлення аномалій."""

    run_uuid: str
    analysis_run_id: Optional[int] = None
    status: str
    detectors_executed: List[str]
    total_entities_analyzed: int
    total_anomalies_detected: int
    summaries: Dict[str, DetectorRunSummary] = Field(default_factory=dict)
    results: List[AnomalyDetectionResult] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime
