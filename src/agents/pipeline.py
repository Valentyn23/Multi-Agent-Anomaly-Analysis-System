"""Оркестратор запуску мультиагентної системи Mesa та збереження результатів у PostgreSQL."""

import json
import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import sessionmaker

from src.agents.config import MultiAgentConfig
from src.agents.context import AnalysisContext
from src.agents.model import AnomalyAnalysisModel
from src.agents.schemas import FusionEntityResult, MultiAgentRunResult
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import FeatureDataLoader
from src.anomaly_detection.result_repository import AnomalyResultRepository
from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.database.postgres import get_session_factory

logger = logging.getLogger(__name__)


class MultiAgentPipeline:
    """Координує завантаження ознак, запуск Mesa-моделі та запис у PostgreSQL."""

    def __init__(
        self,
        agent_config: Optional[MultiAgentConfig] = None,
        detection_config: Optional[AnomalyDetectionConfig] = None,
        session_factory: Optional[sessionmaker] = None,
    ) -> None:
        self.agent_config = agent_config or MultiAgentConfig()
        self.detection_config = detection_config or AnomalyDetectionConfig()
        self.session_factory = session_factory or get_session_factory()
        self.loader = FeatureDataLoader(session_factory=self.session_factory)
        self.repository = AnomalyResultRepository(session_factory=self.session_factory)

    @staticmethod
    def _fusion_to_detection_records(fusion_results: List[FusionEntityResult]) -> List[AnomalyDetectionResult]:
        """Перетворює підсумкові рішення `FusionAgent` у табличний формат `AnomalyDetectionResult`."""
        now = datetime.now(timezone.utc)
        return [
            AnomalyDetectionResult(
                entity_type=f.entity_type,
                entity_id=f.entity_id,
                company_a_id=f.company_a_id,
                company_b_id=f.company_b_id,
                detector_name="fusion_agent",
                anomaly_score=f.fusion_score,
                is_anomaly=f.is_anomaly,
                status=f.status,
                reason=f.reason,
                details={
                    "risk_level": f.risk_level,
                    "agreement_ratio": f.agreement_ratio,
                    "agents_available": f.agents_available,
                    "agents_flagged": f.agents_flagged,
                    "agents_insufficient": f.agents_insufficient,
                    "normalized_scores": f.normalized_scores,
                    "agent_statuses": f.agent_statuses,
                },
                created_at=now,
            )
            for f in fusion_results
        ]

    def run_with_context(self, context: AnalysisContext, save: bool = True) -> MultiAgentRunResult:
        """Виконує мультиагентну модель на готовому `AnalysisContext` (зручно для тестів і експериментів)."""
        model = AnomalyAnalysisModel(context=context)
        model.step()
        overall_status = model.determine_overall_status()
        finished_at = context.finished_at or datetime.now(timezone.utc)

        all_detections: List[AnomalyDetectionResult] = []
        for agent_name in ("behavioral_agent", "isolation_forest_agent", "statistical_agent", "graph_agent"):
            all_detections.extend(context.agent_results.get(agent_name, []))
        all_detections.extend(self._fusion_to_detection_records(context.fusion_results))

        analysis_run_id: Optional[int] = None
        if save:
            agent_status_summary = {
                name: {
                    "status": rep.status,
                    "valid_entities": rep.valid_entities,
                    "anomalies_count": rep.anomalies_count,
                    "error": rep.error_message,
                }
                for name, rep in context.agent_reports.items()
            }
            notes_json = json.dumps(
                {
                    "activation_order": context.activation_order,
                    "agent_statuses": agent_status_summary,
                },
                ensure_ascii=False,
            )
            analysis_run_id = self.repository.save_run(
                run_uuid=context.run_uuid,
                detectors_executed=context.activation_order,
                results=all_detections,
                status=overall_status,
                started_at=context.started_at,
                finished_at=finished_at,
                notes=notes_json,
            )
            context.analysis_run_id = analysis_run_id

        fusion_anomalies = sum(1 for r in context.fusion_results if r.is_anomaly)
        logger.info(
            "MultiAgentPipeline (%s): status=%s, agents=%s, fusion_entities=%d, anomalies=%d",
            context.run_uuid,
            overall_status,
            context.activation_order,
            len(context.fusion_results),
            fusion_anomalies,
        )

        return MultiAgentRunResult(
            run_uuid=context.run_uuid,
            analysis_run_id=analysis_run_id,
            status=overall_status,
            activation_order=list(context.activation_order),
            agent_reports=dict(context.agent_reports),
            fusion_results=list(context.fusion_results),
            total_entities_analyzed=len(context.fusion_results),
            total_anomalies_detected=fusion_anomalies,
            started_at=context.started_at,
            finished_at=finished_at,
        )

    def run(self, save: bool = True) -> MultiAgentRunResult:
        """Завантажує актуальні ознаки з PostgreSQL і запускає повний цикл аналізу Mesa."""
        companies, pairs = self.loader.load_all()
        context = AnalysisContext(
            company_features=companies,
            pair_features=pairs,
            config=self.agent_config,
            detection_config=self.detection_config,
        )
        return self.run_with_context(context=context, save=save)
