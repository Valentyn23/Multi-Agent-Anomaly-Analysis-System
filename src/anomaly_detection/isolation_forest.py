"""Детектор аномалій на базі алгоритму Isolation Forest (scikit-learn)."""

from typing import List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.anomaly_detection.config import IsolationForestConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectorRunSummary


class IsolationForestDetector:
    """Виявлення нетипової поведінки компаній методом Isolation Forest без учителя.

    Підтримує два режими без дублювання логіки:
    - `detect(records)` — однорідний unsupervised аналіз вибірки;
    - `fit(train_records)` + `predict(test_records)` — суворе розділення train/test
      без витоку тестових статистик у StandardScaler або модель.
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
        self._is_fitted: bool = False
        self._fit_error_msg: str = "Модель Isolation Forest ще не навчена."
        self._scaler: Optional[StandardScaler] = None
        self._model: Optional[IsolationForest] = None
        self._active_indices: List[int] = []
        self._active_features: List[str] = []
        self._dropped_constant: List[str] = []
        self._medians: Optional[np.ndarray] = None
        self._feature_stds: Optional[np.ndarray] = None

    def _split_valid_records(
        self, records: List[CompanyFeatureRecord]
    ) -> Tuple[List[CompanyFeatureRecord], List[List[float]], List[AnomalyDetectionResult]]:
        valid_records: List[CompanyFeatureRecord] = []
        valid_rows: List[List[float]] = []
        invalid_results: List[AnomalyDetectionResult] = []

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

        return valid_records, valid_rows, invalid_results

    def _insufficient_summary(
        self,
        total_records: int,
        valid_records: List[CompanyFeatureRecord],
        invalid_results: List[AnomalyDetectionResult],
        message: str,
        extra_details: Optional[dict] = None,
    ) -> DetectorRunSummary:
        results = [
            AnomalyDetectionResult(
                entity_type="company",
                entity_id=rec.company_id,
                detector_name=self.DETECTOR_NAME,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason=message,
                details={"edrpou": rec.edrpou, **(extra_details or {})},
            )
            for rec in valid_records
        ] + invalid_results
        return DetectorRunSummary(
            detector_name=self.DETECTOR_NAME,
            status="insufficient_data",
            total_entities=total_records,
            valid_entities=len(valid_records),
            anomalies_count=0,
            message=message,
            results=results,
        )

    def fit(self, train_records: List[CompanyFeatureRecord]) -> "IsolationForestDetector":
        """Навчає StandardScaler та IsolationForest виключно на train-вибірці."""
        self._is_fitted = False
        valid_records, valid_rows, _ = self._split_valid_records(train_records)
        n_valid = len(valid_records)
        if n_valid < self.config.min_companies:
            self._fit_error_msg = (
                f"Недостатньо валідних компаній для Isolation Forest: {n_valid} "
                f"(мінімум {self.config.min_companies})."
            )
            return self

        matrix = np.asarray(valid_rows, dtype=np.float64)
        stds = np.std(matrix, axis=0)
        non_const_mask = stds > 1e-12
        self._active_indices = [idx for idx, keep in enumerate(non_const_mask) if keep]
        self._active_features = [self.CANDIDATE_FEATURES[idx] for idx in self._active_indices]
        self._dropped_constant = [
            self.CANDIDATE_FEATURES[idx] for idx, keep in enumerate(non_const_mask) if not keep
        ]

        if not self._active_features:
            self._fit_error_msg = "Усі ознаки мають нульову дисперсію (константні значення)."
            return self

        x_active = matrix[:, self._active_indices]
        self._scaler = StandardScaler().fit(x_active)
        x_scaled = self._scaler.transform(x_active)

        max_samples = self.config.max_samples
        if isinstance(max_samples, int) and max_samples > n_valid:
            max_samples = n_valid

        self._model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            max_samples=max_samples,
        ).fit(x_scaled)

        self._medians = np.median(x_active, axis=0)
        self._feature_stds = np.std(x_active, axis=0)
        self._is_fitted = True
        self._fit_error_msg = ""
        return self

    def predict(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Застосовує вже навчений на train скейлер і IsolationForest без донавчання на test."""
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

        valid_records, valid_rows, invalid_results = self._split_valid_records(records)
        if not self._is_fitted or self._scaler is None or self._model is None:
            return self._insufficient_summary(
                len(records),
                valid_records,
                invalid_results,
                self._fit_error_msg,
                extra_details={"valid_count": len(valid_records), "min_required": self.config.min_companies},
            )

        if not valid_records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=len(records),
                valid_entities=0,
                anomalies_count=0,
                message="Усі записи мають пропуски NaN/Inf.",
                results=invalid_results,
            )

        matrix = np.asarray(valid_rows, dtype=np.float64)
        x_active = matrix[:, self._active_indices]
        x_scaled = self._scaler.transform(x_active)

        predictions = self._model.predict(x_scaled)
        decision_vals = self._model.decision_function(x_scaled)
        raw_anomaly_scores = -self._model.score_samples(x_scaled)

        assert self._medians is not None and self._feature_stds is not None
        medians = self._medians
        feature_stds = self._feature_stds

        results: List[AnomalyDetectionResult] = []
        anomalies_count = 0

        for row_idx, rec in enumerate(valid_records):
            is_anom = bool(predictions[row_idx] == -1)
            if is_anom:
                anomalies_count += 1
            score = round(float(raw_anomaly_scores[row_idx]), 6)
            dec_val = round(float(decision_vals[row_idx]), 6)

            deviations: List[Tuple[str, float, float]] = []
            for f_pos, fname in enumerate(self._active_features):
                val = float(x_active[row_idx, f_pos])
                std_f = float(feature_stds[f_pos])
                z_approx = abs(val - float(medians[f_pos])) / std_f if std_f > 1e-12 else 0.0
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
                        "used_features": list(self._active_features),
                        "dropped_constant_features": list(self._dropped_constant),
                        "top_deviating_features": {name: round(z, 3) for name, z, _ in deviations[:3]},
                    },
                )
            )

        results.extend(invalid_results)
        return DetectorRunSummary(
            detector_name=self.DETECTOR_NAME,
            status="success",
            total_entities=len(records),
            valid_entities=len(valid_records),
            anomalies_count=anomalies_count,
            message=(
                f"Isolation Forest виконано на {len(valid_records)} компаніях "
                f"({len(self._active_features)} ознак): виявлено {anomalies_count} потенційних аномалій."
            ),
            results=results,
        )

    def detect(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Запускає unsupervised аналіз на переданій вибірці компаній."""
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
        self.fit(records)
        return self.predict(records)
