"""Оркестратор запуску мультиагентної системи Mesa та збереження результатів у PostgreSQL."""

import json
import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import sessionmaker

from src.agents.config import MultiAgentConfig
from src.agents.context import AnalysisContext
from src.agents.model import AnomalyAnalysisModel
from src.agents.reputation import AgentReputationRegistry
from src.agents.schemas import FusionEntityResult, MultiAgentRunResult
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import FeatureDataLoader
from src.anomaly_detection.result_repository import AnomalyResultRepository
from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.database.models.anomaly import AgentReputationHistory, ConsensusEvent
from src.database.postgres import get_session_factory

logger = logging.getLogger(__name__)


class MultiAgentPipeline:
    """Координує завантаження ознак, запуск Mesa-моделі та запис у PostgreSQL."""

    def __init__(
        self,
        agent_config: Optional[MultiAgentConfig] = None,
        detection_config: Optional[AnomalyDetectionConfig] = None,
        reputation_registry: Optional[AgentReputationRegistry] = None,
        session_factory: Optional[sessionmaker] = None,
    ) -> None:
        self.agent_config = agent_config or MultiAgentConfig()
        self.detection_config = detection_config or AnomalyDetectionConfig()
        self.reputation_registry = reputation_registry or AgentReputationRegistry(
            config=self.agent_config.reputation,
            initial_weights=self.agent_config.fusion.weights,
        )
        self.session_factory = session_factory or get_session_factory()
        self.loader = FeatureDataLoader(session_factory=self.session_factory)
        self.repository = AnomalyResultRepository(session_factory=self.session_factory)

    @staticmethod
    def _fusion_to_detection_records(fusion_results: List[FusionEntityResult]) -> List[AnomalyDetectionResult]:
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

    def run_with_context(
        self,
        context: AnalysisContext,
        save: bool = True,
        execution_mode: str = "adaptive_mesa",
        sub_mode: Optional[str] = "adaptive_consensus",
    ) -> MultiAgentRunResult:
        """Виконує мультиагентну модель на готовому `AnalysisContext`."""
        if context.reputation_registry is None:
            context.reputation_registry = self.reputation_registry

        model = AnomalyAnalysisModel(context=context)
        model.step()
        overall_status = model.determine_overall_status()
        finished_at = context.finished_at or datetime.now(timezone.utc)
        runtime_seconds = round((finished_at - context.started_at).total_seconds(), 4)

        all_detections: List[AnomalyDetectionResult] = []
        for agent_name in ("behavioral_agent", "isolation_forest_agent", "statistical_agent", "graph_agent"):
            all_detections.extend(context.agent_results.get(agent_name, []))
        for round_num in sorted(context.reverification_results.keys()):
            for agent_name, rev_list in context.reverification_results[round_num].items():
                all_detections.extend(rev_list)
        all_detections.extend(self._fusion_to_detection_records(context.fusion_results))

        failed_agents_cnt = sum(1 for rep in context.agent_reports.values() if rep.status == "failed")
        trust_snapshot = dict(context.reputation_registry.trust_scores)
        weights_snapshot = dict(context.reputation_registry.weights)
        fusion_anomalies = sum(1 for r in context.fusion_results if r.is_anomaly)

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
                    "trust_scores": trust_snapshot,
                    "adaptive_weights": weights_snapshot,
                },
                ensure_ascii=False,
            )

            unpersisted_history = context.reputation_registry.get_unpersisted_history()
            session = self.session_factory()
            try:
                run_obj = self.repository.save_run_in_session(
                    session=session,
                    run_uuid=context.run_uuid,
                    detectors_executed=context.activation_order,
                    results=all_detections,
                    status=overall_status,
                    started_at=context.started_at,
                    finished_at=finished_at,
                    notes=notes_json,
                )
                run_obj.execution_mode = execution_mode
                run_obj.sub_mode = sub_mode
                run_obj.runtime_seconds = runtime_seconds
                run_obj.reverification_count = len(context.consensus_events)
                run_obj.failed_agents_count = failed_agents_cnt
                run_obj.total_entities_analyzed = len(context.fusion_results)
                run_obj.total_anomalies_detected = fusion_anomalies

                for ev in context.consensus_events:
                    session.add(
                        ConsensusEvent(
                            analysis_run_id=run_obj.id,
                            entity_type=ev.entity_type,
                            company_id=ev.entity_id if ev.entity_type == "company" else None,
                            company_a_id=ev.company_a_id,
                            company_b_id=ev.company_b_id,
                            round_number=ev.round_number,
                            trigger_reason=ev.trigger_reason,
                            target_agents=ev.target_agents,
                            initial_scores=ev.initial_scores,
                            reverified_scores=ev.reverified_scores,
                            resolved_status=ev.resolved_status,
                        )
                    )

                for rep_rec in unpersisted_history:
                    session.add(
                        AgentReputationHistory(
                            analysis_run_id=run_obj.id,
                            agent_name=rep_rec.agent_name,
                            anomaly_type=rep_rec.anomaly_type,
                            previous_trust_score=rep_rec.previous_trust_score,
                            new_trust_score=rep_rec.new_trust_score,
                            previous_weight=rep_rec.previous_weight,
                            new_weight=rep_rec.new_weight,
                            feedback_source=rep_rec.feedback_source,
                            reason=rep_rec.reason,
                        )
                    )

                session.commit()
                context.reputation_registry.mark_history_persisted()
                analysis_run_id = run_obj.id
                context.analysis_run_id = analysis_run_id
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

        return MultiAgentRunResult(
            run_uuid=context.run_uuid,
            analysis_run_id=analysis_run_id,
            status=overall_status,
            activation_order=list(context.activation_order),
            agent_reports=dict(context.agent_reports),
            fusion_results=list(context.fusion_results),
            consensus_events=list(context.consensus_events),
            reverification_count=len(context.consensus_events),
            agent_trust_scores=trust_snapshot,
            adaptive_weights=weights_snapshot,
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
            reputation_registry=self.reputation_registry,
        )
        return self.run_with_context(context=context, save=save)
