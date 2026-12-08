"""Детектор аномалій на базі алгоритму Isolation Forest (scikit-learn)."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.anomaly_detection.config import IsolationForestConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectorRunSummary


class IsolationForestDetector:
    """Виявлення нетипової поведінки компаній методом Isolation Forest без учителя.

    Політика обробки пропусків: записи з NaN або нескінченними значеннями у вхідних
    ознаках не заповнюються штучними константами, а позначаються статусом
    `insufficient_data`, щоб уникнути створення штучних аномалій.
    """

    DETECTOR_NAME = "isolation_forest"
    CANDIDATE_FEATURES: Tuple[str, ...] = (
        "total_participations",
        "total_wins",
        "win_rate",
        "avg_competitors",
        "avg_tender_participants",
        "repeat_co_participation_rate",
        "co_bidding_neighbors_count",
        "degree_centrality",
        "pagerank",
    )

    def __init__(self, config: Optional[IsolationForestConfig] = None) -> None:
        self.config = config or IsolationForestConfig()

    def detect(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Запускає аналіз компаній на основі переданих ознак Етапу 6."""
        if not records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=0,
                valid_entities=0,
                anomalies_count=0,
                message="Відсутні дані CompanyFeatures для аналізу Isolation Forest.",
                results=[],
            )

        valid_records: List[CompanyFeatureRecord] = []
        invalid_results: List[AnomalyDetectionResult] = []
        valid_rows: List[List[float]] = []

        for rec in records:
            values = [float(getattr(rec, col)) for col in self.CANDIDATE_FEATURES]
            if not all(np.isfinite(values)):
                invalid_results.append(
                    AnomalyDetectionResult(
                        entity_type="company",
                        entity_id=rec.company_id,
                        detector_name=self.DETECTOR_NAME,
                        anomaly_score=0.0,
                        is_anomaly=False,
                        status="insufficient_data",
                        reason="Компанія має пропущені або нескінченні значення (NaN/Inf) і виключена без штучної імпутації.",
                        details={"edrpou": rec.edrpou, "used_features": []},
                    )
                )
            else:
                valid_records.append(rec)
                valid_rows.append(values)

        n_valid = len(valid_records)
        if n_valid < self.config.min_companies:
            insufficient_msg = (
                f"Недостатньо валідних компаній для Isolation Forest: {n_valid} "
                f"(мінімум {self.config.min_companies})."
            )
            results = [
                AnomalyDetectionResult(
                    entity_type="company",
                    entity_id=rec.company_id,
                    detector_name=self.DETECTOR_NAME,
                    anomaly_score=0.0,
                    is_anomaly=False,
                    status="insufficient_data",
                    reason=insufficient_msg,
                    details={"edrpou": rec.edrpou, "valid_count": n_valid, "min_required": self.config.min_companies},
                )
                for rec in valid_records
            ] + invalid_results
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=len(records),
                valid_entities=n_valid,
                anomalies_count=0,
                message=insufficient_msg,
                results=results,
            )

        matrix = np.asarray(valid_rows, dtype=np.float64)
        stds = np.std(matrix, axis=0)
        non_const_mask = stds > 1e-12
        active_indices = [idx for idx, keep in enumerate(non_const_mask) if keep]
        active_features = [self.CANDIDATE_FEATURES[idx] for idx in active_indices]
        dropped_constant = [
            self.CANDIDATE_FEATURES[idx] for idx, keep in enumerate(non_const_mask) if not keep
        ]

        if not active_features:
            msg = "Усі ознаки мають нульову дисперсію (константні значення)."
            results = [
                AnomalyDetectionResult(
                    entity_type="company",
                    entity_id=rec.company_id,
                    detector_name=self.DETECTOR_NAME,
                    anomaly_score=0.0,
                    is_anomaly=False,
                    status="insufficient_data",
                    reason=msg,
                    details={"edrpou": rec.edrpou, "dropped_constant_features": dropped_constant},
                )
                for rec in valid_records
            ] + invalid_results
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=len(records),
                valid_entities=n_valid,
                anomalies_count=0,
                message=msg,
                results=results,
            )

        x_active = matrix[:, active_indices]
        x_scaled = StandardScaler().fit_transform(x_active)

        max_samples = self.config.max_samples
        if isinstance(max_samples, int) and max_samples > n_valid:
            max_samples = n_valid

        model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            max_samples=max_samples,
        )
        predictions = model.fit_predict(x_scaled)
        decision_vals = model.decision_function(x_scaled)
        # score_samples повертає значення у [-1, 0]; інверсія робить score > 0 (більше = сильніша аномальність)
        raw_anomaly_scores = -model.score_samples(x_scaled)

        # Медіана та розмах для зрозумілого пояснення найвідхиленіших ознак
        medians = np.median(x_active, axis=0)
        feature_stds = np.std(x_active, axis=0)

        results: List[AnomalyDetectionResult] = []
        anomalies_count = 0

        for row_idx, rec in enumerate(valid_records):
            is_anom = bool(predictions[row_idx] == -1)
            if is_anom:
                anomalies_count += 1
            score = round(float(raw_anomaly_scores[row_idx]), 6)
            dec_val = round(float(decision_vals[row_idx]), 6)

            # Топ-3 ознаки за відхиленням від загальної сукупності
            deviations: List[Tuple[str, float, float]] = []
            for f_pos, fname in enumerate(active_features):
                val = float(x_active[row_idx, f_pos])
                z_approx = abs(val - float(medians[f_pos])) / float(feature_stds[f_pos])
                deviations.append((fname, z_approx, val))
            deviations.sort(key=lambda item: item[1], reverse=True)
            top_feats = [f"{name}={val:.3f}" for name, _, val in deviations[:3]]

            if is_anom:
                reason = (
                    f"Потенційно нетиповий профіль активності за Isolation Forest "
                    f"(найбільші відхилення: {', '.join(top_feats)})."
                )
            else:
                reason = "Поведінкові та графові показники в межах типового розподілу сукупності."

            results.append(
                AnomalyDetectionResult(
                    entity_type="company",
                    entity_id=rec.company_id,
                    detector_name=self.DETECTOR_NAME,
                    anomaly_score=score,
                    is_anomaly=is_anom,
                    status="success",
                    reason=reason,
                    details={
                        "edrpou": rec.edrpou,
                        "decision_function": dec_val,
                        "used_features": active_features,
                        "dropped_constant_features": dropped_constant,
                        "top_deviating_features": {name: round(z, 3) for name, z, _ in deviations[:3]},
                    },
                )
            )

        results.extend(invalid_results)
        return DetectorRunSummary(
            detector_name=self.DETECTOR_NAME,
            status="success",
            total_entities=len(records),
            valid_entities=n_valid,
            anomalies_count=anomalies_count,
            message=(
                f"Isolation Forest виконано на {n_valid} компаніях "
                f"({len(active_features)} ознак): виявлено {anomalies_count} потенційних аномалій."
            ),
            results=results,
        )
