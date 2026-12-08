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

    На відміну від деревоподібного Isolation Forest та одномірного Z-score, One-Class SVM
    будує нелінійну відокремлювальну гіперповерхню в RBF-просторі ознак навколо нормальної
    сукупності учасників закупівель.
    """

    DETECTOR_NAME = "one_class_svm"
    CANDIDATE_FEATURES: Tuple[str, ...] = IsolationForestDetector.CANDIDATE_FEATURES

    def __init__(self, config: Optional[OneClassSVMConfig] = None) -> None:
        self.config = config or OneClassSVMConfig()

    def detect(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Навчає One-Class SVM на валідних компаніях і повертає уніфіковані результати."""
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
                        reason="Компанія містить пропущені або нескінченні значення (NaN/Inf) і виключена без штучної імпутації.",
                        details={"edrpou": rec.edrpou, "used_features": []},
                    )
                )
            else:
                valid_records.append(rec)
                valid_rows.append(values)

        n_valid = len(valid_records)
        if n_valid < self.config.min_companies:
            msg = (
                f"Недостатньо валідних компаній для One-Class SVM: {n_valid} "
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
                    reason=msg,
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
                message=msg,
                results=results,
            )

        matrix = np.asarray(valid_rows, dtype=np.float64)
        stds = np.std(matrix, axis=0)
        active_indices = [idx for idx, s in enumerate(stds) if s > 1e-12]
        active_features = [self.CANDIDATE_FEATURES[idx] for idx in active_indices]
        dropped_constant = [self.CANDIDATE_FEATURES[idx] for idx, s in enumerate(stds) if s <= 1e-12]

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

        model = OneClassSVM(
            kernel=self.config.kernel,
            nu=self.config.nu,
            gamma=self.config.gamma,
        )
        predictions = model.fit_predict(x_scaled)
        decision_vals = model.decision_function(x_scaled)

        medians = np.median(x_active, axis=0)
        feature_stds = np.std(x_active, axis=0)

        results: List[AnomalyDetectionResult] = []
        anomalies_count = 0

        for row_idx, rec in enumerate(valid_records):
            is_anom = bool(predictions[row_idx] == -1)
            if is_anom:
                anomalies_count += 1

            dec_val = float(decision_vals[row_idx])
            # Сигмоїдне перетворення -decision_function: гарантує [0, 1], >0.5 для аномалій (dec < 0)
            clamped_neg = max(-30.0, min(30.0, -dec_val))
            score = round(1.0 / (1.0 + math.exp(-clamped_neg)), 6)

            deviations = sorted(
                [
                    (
                        active_features[f_pos],
                        abs(float(x_active[row_idx, f_pos]) - float(medians[f_pos])) / float(feature_stds[f_pos]),
                        float(x_active[row_idx, f_pos]),
                    )
                    for f_pos in range(len(active_features))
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
                f"One-Class SVM виконано на {n_valid} компаніях ({len(active_features)} ознак): "
                f"виявлено {anomalies_count} потенційних аномалій."
            ),
            results=results,
        )
