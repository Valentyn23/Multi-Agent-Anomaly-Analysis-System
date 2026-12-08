"""РЕЖИМ 2: Статичний ансамбль (Averaging та Voting) без Mesa, репутації та адаптації."""

from collections import defaultdict
from datetime import datetime, timezone
import math
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from src.agents.reputation import make_entity_key
from src.agents.schemas import RiskLevel
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord
from src.anomaly_detection.graph_detector import GraphAnomalyDetector
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.one_class_svm import OneClassSVMDetector
from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.experiments.schemas import (
    EntityPrediction,
    ExperimentRunResult,
    StaticEnsembleMethod,
)

EntityKey = Tuple[str, Tuple[int, ...]]


class StaticEnsembleConfig(BaseModel):
    """Конфігурація статичного ансамблю (контрольний базовий режим)."""

    method: StaticEnsembleMethod = "averaging"
    min_votes: int = Field(
        default=2,
        ge=1,
        description="Кількість позитивних голосів детекторів для визнання аномальності в режимі Voting",
    )
    anomaly_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Поріг усередненої оцінки для is_anomaly у режимі Averaging",
    )
    high_risk_threshold: float = Field(default=0.65, ge=0.0, le=1.0)


class StaticEnsembleRunner:
    """Класичний статичний ансамбль: Isolation Forest + Graph Analysis + One-Class SVM."""

    def __init__(
        self,
        ensemble_config: Optional[StaticEnsembleConfig] = None,
        detection_config: Optional[AnomalyDetectionConfig] = None,
    ) -> None:
        self.ensemble_config = ensemble_config or StaticEnsembleConfig()
        self.detection_config = detection_config or AnomalyDetectionConfig()
        self.if_detector = IsolationForestDetector(self.detection_config.isolation_forest)
        self.graph_detector = GraphAnomalyDetector(self.detection_config.graph)
        self.svm_detector = OneClassSVMDetector(self.detection_config.one_class_svm)

    @staticmethod
    def normalize_score(
        detector_name: str,
        res: AnomalyDetectionResult,
        if_bounds: Tuple[float, float],
    ) -> float:
        """Спільна методика приведення оцінок детекторів до [0.0, 1.0]."""
        raw = float(res.anomaly_score)
        if detector_name in ("graph_detector", "one_class_svm"):
            return round(min(1.0, max(0.0, raw)), 6)
        if detector_name == "isolation_forest":
            dec_val = res.details.get("decision_function")
            if isinstance(dec_val, (int, float)) and math.isfinite(float(dec_val)):
                clamped = max(-30.0, min(30.0, 8.0 * float(dec_val)))
                return round(1.0 / (1.0 + math.exp(clamped)), 6)
            s_min, s_max = if_bounds
            if s_max > s_min:
                return round(min(1.0, max(0.0, (raw - s_min) / (s_max - s_min))), 6)
            return 1.0 if res.is_anomaly else 0.0
        return round(min(1.0, max(0.0, raw)), 6)

    def _classify_risk(self, score: float) -> RiskLevel:
        if score >= self.ensemble_config.high_risk_threshold:
            return "high"
        if score >= self.ensemble_config.anomaly_threshold:
            return "medium"
        return "low"

    def run(
        self,
        companies: List[CompanyFeatureRecord],
        pairs: List[PairFeatureRecord],
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
    ) -> ExperimentRunResult:
        started_at = datetime.now(timezone.utc)
        detector_results: Dict[str, List[AnomalyDetectionResult]] = {}
        detector_statuses: Dict[str, str] = {}
        errors: Dict[str, str] = {}

        # Запускаємо три незалежні детектори Режиму 1 послідовно без Mesa
        def _run_if():
            if train_companies is not None:
                return self.if_detector.fit(train_companies).predict(companies)
            return self.if_detector.detect(companies)

        def _run_svm():
            if train_companies is not None:
                return self.svm_detector.fit(train_companies).predict(companies)
            return self.svm_detector.detect(companies)

        detectors = [
            ("isolation_forest", _run_if),
            ("graph_detector", lambda: self.graph_detector.detect(companies, pairs)),
            ("one_class_svm", _run_svm),
        ]
        for name, fn in detectors:
            try:
                summary = fn()
                detector_results[name] = summary.results
                detector_statuses[name] = summary.status
            except Exception as exc:
                detector_results[name] = []
                detector_statuses[name] = "failed"
                errors[name] = f"{type(exc).__name__}: {exc}"

        if_valid = [r.anomaly_score for r in detector_results.get("isolation_forest", []) if r.status == "success"]
        if_bounds = (min(if_valid), max(if_valid)) if if_valid else (0.0, 0.0)

        grouped: Dict[EntityKey, Dict[str, AnomalyDetectionResult]] = defaultdict(dict)
        pair_id_lookup: Dict[Tuple[int, int], int] = {}
        for dname, res_list in detector_results.items():
            for r in res_list:
                key = make_entity_key(r)
                if key is None:
                    continue
                grouped[key][dname] = r
                if key[0] == "company_pair" and r.entity_id is not None:
                    pair_id_lookup[key[1]] = int(r.entity_id)  # type: ignore[index]

        ordered_keys = sorted(grouped.keys(), key=lambda k: (0 if k[0] == "company" else 1, k[1]))
        predictions: List[EntityPrediction] = []

        for entity_type, ids_tuple in ordered_keys:
            dmap = grouped[(entity_type, ids_tuple)]
            entity_id = ids_tuple[0] if entity_type == "company" else pair_id_lookup.get(ids_tuple)  # type: ignore[arg-type]
            comp_a = None if entity_type == "company" else ids_tuple[0]
            comp_b = None if entity_type == "company" else ids_tuple[1]

            norm_scores: Dict[str, float] = {}
            statuses: Dict[str, str] = {}
            votes = 0
            valid_cnt = 0

            for dname, r in dmap.items():
                statuses[dname] = r.status
                if r.status == "success":
                    valid_cnt += 1
                    norm_scores[dname] = self.normalize_score(dname, r, if_bounds)
                    if r.is_anomaly:
                        votes += 1
            for failed_name, err_st in detector_statuses.items():
                if err_st == "failed":
                    statuses.setdefault(failed_name, "error")

            if valid_cnt == 0:
                predictions.append(
                    EntityPrediction(
                        entity_type=entity_type,  # type: ignore[arg-type]
                        entity_id=entity_id,
                        company_a_id=comp_a,
                        company_b_id=comp_b,
                        score=0.0,
                        is_anomaly=False,
                        risk_level="insufficient_data",
                        status="insufficient_data",
                        reason="Усі детектори ансамблю повернули insufficient_data або помилку.",
                        details={"statuses": statuses, "normalized_scores": norm_scores},
                    )
                )
                continue

            if self.ensemble_config.method == "averaging":
                score = round(sum(norm_scores.values()) / valid_cnt, 6)
                risk = self._classify_risk(score)
                is_anom = score >= self.ensemble_config.anomaly_threshold
                reason = (
                    f"Static Averaging: score={score:.3f} (поріг={self.ensemble_config.anomaly_threshold}), "
                    f"валідних детекторів={valid_cnt}."
                )
            else:
                effective_required = min(self.ensemble_config.min_votes, valid_cnt)
                score = round(votes / valid_cnt, 6)
                is_anom = votes >= effective_required
                risk = "high" if votes == valid_cnt and is_anom else ("medium" if is_anom else "low")
                reason = (
                    f"Static Voting: голосів={votes}/{valid_cnt} "
                    f"(необхідно={effective_required}, налаштування min_votes={self.ensemble_config.min_votes})."
                )

            predictions.append(
                EntityPrediction(
                    entity_type=entity_type,  # type: ignore[arg-type]
                    entity_id=entity_id,
                    company_a_id=comp_a,
                    company_b_id=comp_b,
                    score=score,
                    is_anomaly=is_anom,
                    risk_level=risk,
                    status="success",
                    reason=reason,
                    details={
                        "method": self.ensemble_config.method,
                        "valid_detectors": valid_cnt,
                        "positive_votes": votes,
                        "normalized_scores": norm_scores,
                        "statuses": statuses,
                    },
                )
            )

        finished_at = datetime.now(timezone.utc)
        runtime_s = round((finished_at - started_at).total_seconds(), 4)
        failed_cnt = len(errors)

        if failed_cnt == len(detectors):
            overall_status = "failed"
        elif failed_cnt > 0 or any(s == "insufficient_data" for s in detector_statuses.values()):
            overall_status = "partial" if any(p.status == "success" for p in predictions) else "insufficient_data"
        else:
            overall_status = "completed"

        return ExperimentRunResult(
            run_uuid=uuid4().hex,
            mode="static_ensemble",
            sub_mode=self.ensemble_config.method,
            config_snapshot=self.ensemble_config.model_dump(),
            status=overall_status,
            started_at=started_at,
            finished_at=finished_at,
            runtime_seconds=runtime_s,
            detector_results=detector_results,
            predictions=predictions,
            total_entities=len(predictions),
            anomalies_detected=sum(1 for p in predictions if p.is_anomaly),
            reverification_count=0,
            failed_detectors_count=failed_cnt,
            errors=errors,
        )
