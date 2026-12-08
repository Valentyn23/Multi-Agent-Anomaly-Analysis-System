"""Єдиний інтерфейс запуску трьох експериментальних режимів виявлення аномалій."""

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from src.agents.config import MultiAgentConfig
from src.agents.context import AnalysisContext
from src.agents.pipeline import MultiAgentPipeline
from src.agents.reputation import AgentReputationRegistry
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import (
    CompanyFeatureRecord,
    FeatureDataLoader,
    PairFeatureRecord,
)
from src.anomaly_detection.graph_detector import GraphAnomalyDetector
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.one_class_svm import OneClassSVMDetector
from src.anomaly_detection.result_repository import AnomalyResultRepository
from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.database.postgres import get_session_factory
from src.experiments.schemas import (
    EntityPrediction,
    ExecutionMode,
    ExperimentRunResult,
    IndividualDetectorKind,
    StaticEnsembleMethod,
)
from src.experiments.static_ensemble import StaticEnsembleConfig, StaticEnsembleRunner


class ExperimentRunner:
    """Уніфікований запуск:
    - Режим 1: Individual Detectors (`isolation_forest` | `graph_detector` | `one_class_svm`);
    - Режим 2: Static Ensemble (`averaging` | `voting`);
    - Режим 3: Adaptive Multi-Agent System Mesa (`adaptive_mesa`).
    """

    def __init__(
        self,
        detection_config: Optional[AnomalyDetectionConfig] = None,
        agent_config: Optional[MultiAgentConfig] = None,
        reputation_registry: Optional[AgentReputationRegistry] = None,
        session_factory: Optional[sessionmaker] = None,
    ) -> None:
        self.detection_config = detection_config or AnomalyDetectionConfig()
        self.agent_config = agent_config or MultiAgentConfig()
        self.reputation_registry = reputation_registry or AgentReputationRegistry(
            config=self.agent_config.reputation,
            initial_weights=self.agent_config.fusion.weights,
        )
        self.session_factory = session_factory or get_session_factory()
        self.loader = FeatureDataLoader(session_factory=self.session_factory)
        self.repository = AnomalyResultRepository(session_factory=self.session_factory)

    def _run_individual(
        self,
        detector_kind: IndividualDetectorKind,
        companies: List[CompanyFeatureRecord],
        pairs: List[PairFeatureRecord],
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
    ) -> ExperimentRunResult:
        started_at = datetime.now(timezone.utc)
        errors: Dict[str, str] = {}
        results: List[AnomalyDetectionResult] = []

        if detector_kind == "isolation_forest":
            detector = IsolationForestDetector(self.detection_config.isolation_forest)
            call_fn = (
                (lambda: detector.fit(train_companies).predict(companies))
                if train_companies is not None
                else (lambda: detector.detect(companies))
            )
        elif detector_kind == "one_class_svm":
            detector = OneClassSVMDetector(self.detection_config.one_class_svm)
            call_fn = (
                (lambda: detector.fit(train_companies).predict(companies))
                if train_companies is not None
                else (lambda: detector.detect(companies))
            )
        elif detector_kind == "graph_detector":
            detector = GraphAnomalyDetector(self.detection_config.graph)
            call_fn = lambda: detector.detect(companies, pairs)
        else:
            raise ValueError(f"Невідомий індивідуальний детектор: {detector_kind}")

        try:
            summary = call_fn()
            results = summary.results
            status = "completed" if summary.status == "success" else summary.status
            failed_cnt = 0
        except Exception as exc:
            status = "failed"
            failed_cnt = 1
            errors[detector_kind] = f"{type(exc).__name__}: {exc}"

        predictions = [
            EntityPrediction(
                entity_type=r.entity_type,
                entity_id=r.entity_id,
                company_a_id=r.company_a_id,
                company_b_id=r.company_b_id,
                score=r.anomaly_score,
                is_anomaly=r.is_anomaly,
                risk_level=("insufficient_data" if r.status != "success" else ("high" if r.is_anomaly else "low")),
                status=r.status,
                reason=r.reason,
                details=r.details,
            )
            for r in results
        ]

        finished_at = datetime.now(timezone.utc)
        runtime_s = round((finished_at - started_at).total_seconds(), 4)
        return ExperimentRunResult(
            run_uuid=uuid4().hex,
            mode="individual",
            sub_mode=detector_kind,
            config_snapshot={"detector": detector_kind},
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            runtime_seconds=runtime_s,
            detector_results={detector_kind: results},
            predictions=predictions,
            total_entities=len(predictions),
            anomalies_detected=sum(1 for p in predictions if p.is_anomaly),
            reverification_count=0,
            failed_detectors_count=failed_cnt,
            errors=errors,
        )

    def _run_static_ensemble(
        self,
        method: StaticEnsembleMethod,
        min_votes: int,
        anomaly_threshold: float,
        companies: List[CompanyFeatureRecord],
        pairs: List[PairFeatureRecord],
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
    ) -> ExperimentRunResult:
        runner = StaticEnsembleRunner(
            ensemble_config=StaticEnsembleConfig(
                method=method,
                min_votes=min_votes,
                anomaly_threshold=anomaly_threshold,
            ),
            detection_config=self.detection_config,
        )
        return runner.run(companies, pairs, train_companies=train_companies)

    def _run_adaptive_mesa(
        self,
        companies: List[CompanyFeatureRecord],
        pairs: List[PairFeatureRecord],
        save: bool,
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
    ) -> ExperimentRunResult:
        pipeline = MultiAgentPipeline(
            agent_config=self.agent_config,
            detection_config=self.detection_config,
            reputation_registry=self.reputation_registry,
            session_factory=self.session_factory,
        )
        context = AnalysisContext(
            company_features=companies,
            pair_features=pairs,
            train_company_features=train_companies,
            config=self.agent_config,
            detection_config=self.detection_config,
            reputation_registry=self.reputation_registry,
        )
        ma_res = pipeline.run_with_context(
            context=context,
            save=save,
            execution_mode="adaptive_mesa",
            sub_mode="adaptive_consensus",
        )
        predictions = [
            EntityPrediction(
                entity_type=f.entity_type,
                entity_id=f.entity_id,
                company_a_id=f.company_a_id,
                company_b_id=f.company_b_id,
                score=f.fusion_score,
                is_anomaly=f.is_anomaly,
                risk_level=f.risk_level,
                status=f.status,
                reason=f.reason,
                details=f.details,
            )
            for f in ma_res.fusion_results
        ]
        failed_cnt = sum(1 for rep in ma_res.agent_reports.values() if rep.status == "failed")
        errors = {
            name: (rep.error_message or "failed")
            for name, rep in ma_res.agent_reports.items()
            if rep.status == "failed"
        }
        runtime_s = round((ma_res.finished_at - ma_res.started_at).total_seconds(), 4)
        return ExperimentRunResult(
            run_uuid=ma_res.run_uuid,
            analysis_run_id=ma_res.analysis_run_id,
            mode="adaptive_mesa",
            sub_mode="adaptive_consensus",
            config_snapshot={
                "trust_scores": ma_res.agent_trust_scores,
                "adaptive_weights": ma_res.adaptive_weights,
                "consensus_enabled": self.agent_config.consensus.enabled,
            },
            status=ma_res.status,
            started_at=ma_res.started_at,
            finished_at=ma_res.finished_at,
            runtime_seconds=runtime_s,
            detector_results=dict(context.agent_results),
            predictions=predictions,
            total_entities=len(predictions),
            anomalies_detected=ma_res.total_anomalies_detected,
            reverification_count=ma_res.reverification_count,
            failed_detectors_count=failed_cnt,
            errors=errors,
        )

    def _persist_non_mesa_run(self, res: ExperimentRunResult) -> int:
        all_det: List[AnomalyDetectionResult] = []
        for det_list in res.detector_results.values():
            all_det.extend(det_list)
        if res.mode == "static_ensemble":
            for p in res.predictions:
                all_det.append(
                    AnomalyDetectionResult(
                        entity_type=p.entity_type,
                        entity_id=p.entity_id,
                        company_a_id=p.company_a_id,
                        company_b_id=p.company_b_id,
                        detector_name=f"static_ensemble_{res.sub_mode}",
                        anomaly_score=p.score,
                        is_anomaly=p.is_anomaly,
                        status=p.status,
                        reason=p.reason,
                        details=p.details,
                    )
                )

        session = self.session_factory()
        try:
            run_obj = self.repository.save_run_in_session(
                session=session,
                run_uuid=res.run_uuid,
                detectors_executed=list(res.detector_results.keys()),
                results=all_det,
                status=res.status,
                started_at=res.started_at,
                finished_at=res.finished_at,
                notes=json.dumps({"config": res.config_snapshot, "errors": res.errors}, ensure_ascii=False),
            )
            run_obj.execution_mode = res.mode
            run_obj.sub_mode = res.sub_mode
            run_obj.runtime_seconds = res.runtime_seconds
            run_obj.reverification_count = res.reverification_count
            run_obj.failed_agents_count = res.failed_detectors_count
            run_obj.total_entities_analyzed = res.total_entities
            run_obj.total_anomalies_detected = res.anomalies_detected
            session.commit()
            return run_obj.id
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def run(
        self,
        mode: ExecutionMode,
        detector: IndividualDetectorKind = "isolation_forest",
        ensemble_method: StaticEnsembleMethod = "averaging",
        min_votes: int = 2,
        anomaly_threshold: float = 0.35,
        companies: Optional[List[CompanyFeatureRecord]] = None,
        pairs: Optional[PairFeatureRecord] = None,  # type: ignore[assignment]
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
        save: bool = True,
    ) -> ExperimentRunResult:
        """Уніфікований запуск будь-якого з трьох режимів на даних із БД або переданій вибірці."""
        if companies is None or pairs is None:
            db_companies, db_pairs = self.loader.load_all()
            companies = db_companies if companies is None else companies
            pairs = db_pairs if pairs is None else pairs

        if mode == "individual":
            res = self._run_individual(detector, companies, pairs, train_companies=train_companies)  # type: ignore[arg-type]
            if save:
                res.analysis_run_id = self._persist_non_mesa_run(res)
            return res

        if mode == "static_ensemble":
            res = self._run_static_ensemble(
                ensemble_method,
                min_votes,
                anomaly_threshold,
                companies,
                pairs,  # type: ignore[arg-type]
                train_companies=train_companies,
            )
            if save:
                res.analysis_run_id = self._persist_non_mesa_run(res)
            return res

        if mode == "adaptive_mesa":
            return self._run_adaptive_mesa(companies, pairs, save=save, train_companies=train_companies)  # type: ignore[arg-type]

        raise ValueError(f"Непідтримуваний режим запуску: {mode}")
