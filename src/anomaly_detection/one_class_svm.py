"""Додатковий незалежний ML-детектор аномалій на базі One-Class SVM (scikit-learn)."""

import math
from typing import List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.anomaly_detection.config import OneClassSVMConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectorRunSummary


class OneClassSVMDetector:
    """Виявлення нетипових компаній методом опорних векторів для одного класу (One-Class SVM).

    Підтримує два режими:
    - `detect(records)` — unsupervised навчання та оцінка на поточній сукупності;
    - `fit(train_records)` + `predict(test_records)` — ізольоване навчання скейлера і
      гіперплощини виключно на train із подальшим інференсом на test без витоку даних.
    """

    DETECTOR_NAME = "one_class_svm"
    CANDIDATE_FEATURES: Tuple[str, ...] = IsolationForestDetector.CANDIDATE_FEATURES

    def __init__(self, config: Optional[OneClassSVMConfig] = None) -> None:
        self.config = config or OneClassSVMConfig()
        self._is_fitted: bool = False
        self._fit_error_msg: str = "Модель One-Class SVM ще не навчена."
        self._scaler: Optional[StandardScaler] = None
        self._model: Optional[OneClassSVM] = None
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
                        reason="Компанія містить пропущені або нескінченні значення (NaN/Inf) і виключена без штучної імпутації.",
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

    def fit(self, train_records: List[CompanyFeatureRecord]) -> "OneClassSVMDetector":
        """Навчає StandardScaler та OneClassSVM виключно на train-вибірці."""
        self._is_fitted = False
        valid_records, valid_rows, _ = self._split_valid_records(train_records)
        n_valid = len(valid_records)
        if n_valid < self.config.min_companies:
            self._fit_error_msg = (
                f"Недостатньо валідних компаній для One-Class SVM: {n_valid} "
                f"(мінімум {self.config.min_companies})."
            )
            return self

        matrix = np.asarray(valid_rows, dtype=np.float64)
        stds = np.std(matrix, axis=0)
        self._active_indices = [idx for idx, s in enumerate(stds) if s > 1e-12]
        self._active_features = [self.CANDIDATE_FEATURES[idx] for idx in self._active_indices]
        self._dropped_constant = [self.CANDIDATE_FEATURES[idx] for idx, s in enumerate(stds) if s <= 1e-12]

        if not self._active_features:
            self._fit_error_msg = "Усі ознаки мають нульову дисперсію (константні значення)."
            return self

        x_active = matrix[:, self._active_indices]
        self._scaler = StandardScaler().fit(x_active)
        x_scaled = self._scaler.transform(x_active)

        self._model = OneClassSVM(
            kernel=self.config.kernel,
            nu=self.config.nu,
            gamma=self.config.gamma,
        ).fit(x_scaled)

        self._medians = np.median(x_active, axis=0)
        self._feature_stds = np.std(x_active, axis=0)
        self._is_fitted = True
        self._fit_error_msg = ""
        return self

    def predict(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Оцінює передані компанії навченим на train скейлером і One-Class SVM."""
        if not records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=0,
                valid_entities=0,
                anomalies_count=0,
                message="Відсутні дані CompanyFeatures для аналізу One-Class SVM.",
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

        assert self._medians is not None and self._feature_stds is not None
        medians = self._medians
        feature_stds = self._feature_stds

        results: List[AnomalyDetectionResult] = []
        anomalies_count = 0

        for row_idx, rec in enumerate(valid_records):
            is_anom = bool(predictions[row_idx] == -1)
            if is_anom:
                anomalies_count += 1

            dec_val = float(decision_vals[row_idx])
            # Сигмоїдне перетворення -decision_function: гарантує (0, 1), >0.5 для аномалій (dec < 0)
            clamped_neg = max(-30.0, min(30.0, -dec_val))
            score = round(1.0 / (1.0 + math.exp(-clamped_neg)), 6)

            deviations = sorted(
                [
                    (
                        self._active_features[f_pos],
                        abs(float(x_active[row_idx, f_pos]) - float(medians[f_pos])) / float(feature_stds[f_pos])
                        if float(feature_stds[f_pos]) > 1e-12
                        else 0.0,
                        float(x_active[row_idx, f_pos]),
                    )
                    for f_pos in range(len(self._active_features))
                ],
                key=lambda item: item[1],
                reverse=True,
            )
            top_feats = [f"{name}={val:.3f}" for name, _, val in deviations[:3]]

            reason = (
                f"Об'єкт за межею нормальної області One-Class SVM (основні відхилення: {', '.join(top_feats)})."
                if is_anom
                else "Профіль компанії знаходиться всередині нормальної області One-Class SVM."
            )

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
                        "decision_function": round(dec_val, 6),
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
                f"One-Class SVM виконано на {len(valid_records)} компаніях ({len(self._active_features)} ознак): "
                f"виявлено {anomalies_count} потенційних аномалій."
            ),
            results=results,
        )

    def detect(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Навчає One-Class SVM на переданій сукупності компаній і повертає уніфіковані результати."""
        if not records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=0,
                valid_entities=0,
                anomalies_count=0,
                message="Відсутні дані CompanyFeatures для аналізу One-Class SVM.",
                results=[],
            )
        self.fit(records)
        return self.predict(records)
