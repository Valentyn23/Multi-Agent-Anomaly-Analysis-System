"""Єдиний сервіс координації детекторів виявлення аномалій (Етап 7)."""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import FeatureDataLoader
from src.anomaly_detection.graph_detector import GraphAnomalyDetector
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.one_class_svm import OneClassSVMDetector
from src.anomaly_detection.result_repository import AnomalyResultRepository
from src.anomaly_detection.schemas import (
    AnomalyDetectionResult,
    DetectorRunSummary,
    PipelineRunResult,
)
from src.anomaly_detection.statistical_detector import StatisticalAnomalyDetector
from src.database.postgres import get_session_factory

logger = logging.getLogger(__name__)


class AnomalyDetectionPipeline:
    """Запускає три незалежні детектори аномалій (Isolation Forest, Z-score, Graph)
    та зберігає зведені результати в PostgreSQL без логіки агентного Fusion-рішення.
    """

    def __init__(
        self,
        config: Optional[AnomalyDetectionConfig] = None,
        session_factory: Optional[sessionmaker] = None,
    ) -> None:
        self.config = config or AnomalyDetectionConfig()
        self.session_factory = session_factory or get_session_factory()
        self.loader = FeatureDataLoader(session_factory=self.session_factory)
        self.repository = AnomalyResultRepository(session_factory=self.session_factory)

        self.isolation_forest_detector = IsolationForestDetector(config=self.config.isolation_forest)
        self.one_class_svm_detector = OneClassSVMDetector(config=self.config.one_class_svm)
        self.statistical_detector = StatisticalAnomalyDetector(config=self.config.statistical)
        self.graph_detector = GraphAnomalyDetector(config=self.config.graph)

    def run_isolation_forest(self, save: bool = False) -> DetectorRunSummary:
        """Незалежний запуск методу Isolation Forest на ознаках компаній."""
        started_at = datetime.now(timezone.utc)
        companies, _ = self.loader.load_all()
        summary = self.isolation_forest_detector.detect(companies)
        if save:
            self.repository.save_run(
                run_uuid=uuid4().hex,
                detectors_executed=[summary.detector_name],
                results=summary.results,
                status="completed" if summary.status == "success" else summary.status,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                notes=summary.message,
            )
        return summary

    def run_one_class_svm(self, save: bool = False) -> DetectorRunSummary:
        """Незалежний запуск додаткового ML-методу One-Class SVM."""
        started_at = datetime.now(timezone.utc)
        companies, _ = self.loader.load_all()
        summary = self.one_class_svm_detector.detect(companies)
        if save:
            self.repository.save_run(
                run_uuid=uuid4().hex,
                detectors_executed=[summary.detector_name],
                results=summary.results,
                status="completed" if summary.status == "success" else summary.status,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                notes=summary.message,
            )
        return summary

    @staticmethod
    def _merge_stat_summaries(
        comp_summary: DetectorRunSummary,
        pair_summary: DetectorRunSummary,
    ) -> DetectorRunSummary:
        combined_results = comp_summary.results + pair_summary.results
        valid_total = comp_summary.valid_entities + pair_summary.valid_entities
        return DetectorRunSummary(
            detector_name=comp_summary.detector_name,
            status="success" if valid_total > 0 else "insufficient_data",
            total_entities=len(combined_results),
            valid_entities=valid_total,
            anomalies_count=comp_summary.anomalies_count + pair_summary.anomalies_count,
            message=f"{comp_summary.message} | {pair_summary.message}",
            results=combined_results,
        )

    def run_statistical(self, include_pairs: bool = False, save: bool = False) -> DetectorRunSummary:
        """Незалежний запуск статистичного Z-score детектора."""
        started_at = datetime.now(timezone.utc)
        companies, pairs = self.loader.load_all()
        comp_summary = self.statistical_detector.detect_companies(companies)

        if not include_pairs:
            summary = comp_summary
        else:
            pair_summary = self.statistical_detector.detect_pairs(pairs)
            summary = self._merge_stat_summaries(comp_summary, pair_summary)

        if save:
            self.repository.save_run(
                run_uuid=uuid4().hex,
                detectors_executed=[summary.detector_name],
                results=summary.results,
                status="completed" if summary.status == "success" else summary.status,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                notes=summary.message,
            )
        return summary

    def run_graph(self, save: bool = False) -> DetectorRunSummary:
        """Незалежний запуск графового детектора для компаній та пар компаній."""
        started_at = datetime.now(timezone.utc)
        companies, pairs = self.loader.load_all()
        summary = self.graph_detector.detect(companies, pairs)
        if save:
            self.repository.save_run(
                run_uuid=uuid4().hex,
                detectors_executed=[summary.detector_name],
                results=summary.results,
                status="completed" if summary.status == "success" else summary.status,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                notes=summary.message,
            )
        return summary

    def run(
        self,
        save: bool = True,
        include_statistical_pairs: bool = False,
    ) -> PipelineRunResult:
        """Виконує всі три детектори, зводить результати та зберігає запуск у PostgreSQL."""
        started_at = datetime.now(timezone.utc)
        run_uuid = uuid4().hex

        companies, pairs = self.loader.load_all()

        if_summary = self.isolation_forest_detector.detect(companies)
        stat_summary = self.statistical_detector.detect_companies(companies)
        if include_statistical_pairs and pairs:
            stat_summary = self._merge_stat_summaries(
                stat_summary, self.statistical_detector.detect_pairs(pairs)
            )
        graph_summary = self.graph_detector.detect(companies, pairs)

        summaries: Dict[str, DetectorRunSummary] = {
            if_summary.detector_name: if_summary,
            stat_summary.detector_name: stat_summary,
            graph_summary.detector_name: graph_summary,
        }
        all_results: List[AnomalyDetectionResult] = (
            if_summary.results + stat_summary.results + graph_summary.results
        )

        statuses = {s.status for s in summaries.values()}
        if statuses == {"insufficient_data"}:
            overall_status = "insufficient_data"
        elif "error" in statuses:
            overall_status = "partial"
        elif "insufficient_data" in statuses:
            overall_status = "partial"
        else:
            overall_status = "completed"

        finished_at = datetime.now(timezone.utc)
        detectors_executed = list(summaries.keys())
        total_anomalies = sum(1 for r in all_results if r.is_anomaly)

        analysis_run_id: Optional[int] = None
        if save:
            notes = "; ".join(s.message for s in summaries.values())
            analysis_run_id = self.repository.save_run(
                run_uuid=run_uuid,
                detectors_executed=detectors_executed,
                results=all_results,
                status=overall_status,
                started_at=started_at,
                finished_at=finished_at,
                notes=notes,
            )

        logger.info(
            "AnomalyDetectionPipeline (%s): status=%s, records=%d, anomalies=%d",
            run_uuid,
            overall_status,
            len(all_results),
            total_anomalies,
        )

        return PipelineRunResult(
            run_uuid=run_uuid,
            analysis_run_id=analysis_run_id,
            status=overall_status,
            detectors_executed=detectors_executed,
            total_entities_analyzed=len(all_results),
            total_anomalies_detected=total_anomalies,
            summaries=summaries,
            results=all_results,
            started_at=started_at,
            finished_at=finished_at,
        )
