"""Типізовані схеми для єдиного інтерфейсу трьох режимів та експериментального порівняння."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.agents.schemas import RiskLevel
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectionStatus, EntityType

ExecutionMode = Literal["individual", "static_ensemble", "adaptive_mesa"]
IndividualDetectorKind = Literal["isolation_forest", "graph_detector", "one_class_svm"]
StaticEnsembleMethod = Literal["averaging", "voting"]


class EntityPrediction(BaseModel):
    """Уніфіковане підсумкове рішення по компанії або парі для будь-якого з трьох режимів."""

    entity_type: EntityType
    entity_id: Optional[int] = None
    company_a_id: Optional[int] = None
    company_b_id: Optional[int] = None
    score: float = 0.0
    is_anomaly: bool = False
    risk_level: RiskLevel = "insufficient_data"
    status: DetectionStatus = "insufficient_data"
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ExperimentRunResult(BaseModel):
    """Повний результат одного запуску в режимі Individual, Static Ensemble або Adaptive Mesa."""

    run_uuid: str
    analysis_run_id: Optional[int] = None
    mode: ExecutionMode
    sub_mode: str
    config_snapshot: Dict[str, Any] = Field(default_factory=dict)
    status: str
    started_at: datetime
    finished_at: datetime
    runtime_seconds: float
    detector_results: Dict[str, List[AnomalyDetectionResult]] = Field(default_factory=dict)
    predictions: List[EntityPrediction] = Field(default_factory=list)
    total_entities: int = 0
    anomalies_detected: int = 0
    reverification_count: int = 0
    failed_detectors_count: int = 0
    errors: Dict[str, str] = Field(default_factory=dict)


class ApproachComparisonMetrics(BaseModel):
    """Метрики порівняння одного підходу в експерименті."""

    approach_label: str
    mode: ExecutionMode
    sub_mode: str
    metrics_available: bool = False
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    pr_auc: Optional[float] = None
    false_positives: Optional[int] = None
    false_negatives: Optional[int] = None
    true_positives: Optional[int] = None
    true_negatives: Optional[int] = None
    runtime_seconds: float = 0.0
    processed_entities: int = 0
    anomalies_detected: int = 0
    reverification_count: int = 0
    agent_failures_count: int = 0
    notes: str = ""


class ComparisonReport(BaseModel):
    """Зведений звіт порівняння всіх шести експериментальних підходів."""

    compared_at: datetime
    dataset_entities_count: int
    labeled_entities_count: int
    has_ground_truth: bool
    approaches: List[ApproachComparisonMetrics] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
