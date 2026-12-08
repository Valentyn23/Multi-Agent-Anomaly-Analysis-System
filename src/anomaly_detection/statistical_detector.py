"""Статистичне виявлення аномалій методом Z-score."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.anomaly_detection.config import StatisticalDetectorConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectorRunSummary


class StatisticalAnomalyDetector:
    """Статистичний детектор відхилень за стандартизованою оцінкою Z-score.

    Кожна ознака аналізується лише в межах своєї однорідної сукупності
    (компанії окремо від пар), зі статичною перевіркою мінімальної вибірки
    та відсіюванням ознак з нульовим стандартним відхиленням.
    """

    DETECTOR_NAME = "statistical_zscore"
    COMPANY_FEATURES: Tuple[str, ...] = (
        "total_participations",
        "win_rate",
        "avg_competitors",
        "avg_tender_participants",
        "repeat_co_participation_rate",
        "co_bidding_neighbors_count",
        "degree_centrality",
        "pagerank",
    )
    PAIR_FEATURES: Tuple[str, ...] = (
        "co_participation_count",
        "co_participation_rate",
        "avg_shared_participants",
        "avg_bid_price_diff_pct",
        "common_neighbors_count",
    )

    def __init__(self, config: Optional[StatisticalDetectorConfig] = None) -> None:
        self.config = config or StatisticalDetectorConfig()
        self._fitted_company_stats: Optional[Dict[str, Tuple[float, float]]] = None
        self._fitted_company_meta: Tuple[List[str], List[str], int] = ([], [], 0)

    def _compute_stats(
        self,
        records: list,
        feature_names: Tuple[str, ...],
    ) -> Tuple[Dict[str, Tuple[float, float]], List[str], List[str]]:
        feature_stats: Dict[str, Tuple[float, float]] = {}
        skipped_zero_std: List[str] = []
        skipped_low_n: List[str] = []

        for fname in feature_names:
            finite_vals = np.array(
                [float(getattr(r, fname)) for r in records if np.isfinite(float(getattr(r, fname)))],
                dtype=np.float64,
            )
            if len(finite_vals) < self.config.min_samples:
                skipped_low_n.append(fname)
                continue
            std_val = float(np.std(finite_vals, ddof=0))
            if std_val <= 1e-12:
                skipped_zero_std.append(fname)
                continue
            mean_val = float(np.mean(finite_vals))
            feature_stats[fname] = (mean_val, std_val)

        return feature_stats, skipped_zero_std, skipped_low_n

    def fit_companies(self, train_records: List[CompanyFeatureRecord]) -> "StatisticalAnomalyDetector":
        """Фіксує базові mean/std параметри Z-score виключно на train-вибірці компаній."""
        stats, zero_std, low_n = self._compute_stats(train_records, self.COMPANY_FEATURES)
        self._fitted_company_stats = stats
        self._fitted_company_meta = (zero_std, low_n, len(train_records))
        return self

    def predict_companies(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Обчислює Z-score відносно зафіксованих на train параметрів (без витоку test)."""
        return self._analyze_population(
            records,
            self.COMPANY_FEATURES,
            entity_type="company",
            prefitted=(self._fitted_company_stats, *self._fitted_company_meta)
            if self._fitted_company_stats is not None
            else None,
        )

    def _analyze_population(
        self,
        records: list,
        feature_names: Tuple[str, ...],
        entity_type: str,
        prefitted: Optional[Tuple[Dict[str, Tuple[float, float]], List[str], List[str], int]] = None,
    ) -> DetectorRunSummary:
        if not records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=0,
                valid_entities=0,
                anomalies_count=0,
                message=f"Відсутні записи ({entity_type}) для Z-score аналізу.",
                results=[],
            )

        if prefitted is not None:
            feature_stats, skipped_zero_std, skipped_low_n, train_n = prefitted
            ref_n = train_n
        else:
            feature_stats, skipped_zero_std, skipped_low_n = self._compute_stats(records, feature_names)
            ref_n = len(records)

        if not feature_stats:
            msg = (
                f"Недостатньо валідних спостережень або ненульових дисперсій для Z-score ({entity_type}): "
                f"мінімум спостережень={self.config.min_samples}, у вибірці={ref_n}."
            )
            results = [
                self._build_insufficient_result(rec, entity_type, msg, skipped_zero_std, skipped_low_n)
                for rec in records
            ]
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=len(records),
                valid_entities=0,
                anomalies_count=0,
                message=msg,
                results=results,
            )

        results: List[AnomalyDetectionResult] = []
        valid_entities = 0
        anomalies_count = 0

        for rec in records:
            z_scores: Dict[str, float] = {}
            exceeded: Dict[str, float] = {}
            missing_feats: List[str] = []

            for fname, (mean_val, std_val) in feature_stats.items():
                raw_val = float(getattr(rec, fname))
                if not np.isfinite(raw_val):
                    missing_feats.append(fname)
                    continue
                z_val = (raw_val - mean_val) / std_val
                z_scores[fname] = round(z_val, 4)
                if abs(z_val) >= self.config.z_score_threshold:
                    exceeded[fname] = round(z_val, 4)

            if not z_scores:
                results.append(
                    self._build_insufficient_result(
                        rec,
                        entity_type,
                        "Усі аналізовані числові ознаки запису мають значення NaN/Inf.",
                        skipped_zero_std,
                        skipped_low_n,
                    )
                )
                continue

            valid_entities += 1
            max_abs_z = max(abs(v) for v in z_scores.values())
            dev_count = len(exceeded)
            is_anom = dev_count >= self.config.min_deviation_features
            if is_anom:
                anomalies_count += 1

            exceeded_sorted = sorted(exceeded.items(), key=lambda kv: abs(kv[1]), reverse=True)
            if is_anom:
                parts = [f"{k} (Z={v:+.2f})" for k, v in exceeded_sorted]
                caveat = (
                    " (відхилення за однією ознакою — потребує перевірки чутливості до асиметрії розподілу)"
                    if dev_count == 1
                    else ""
                )
                reason = f"Статистичне відхилення |Z| >= {self.config.z_score_threshold} за {dev_count} ознак(ами): {', '.join(parts)}{caveat}."
            else:
                reason = f"Усі {len(z_scores)} ознак у межах порога |Z| < {self.config.z_score_threshold} (max |Z|={max_abs_z:.2f})."

            results.append(
                AnomalyDetectionResult(
                    entity_type=entity_type,  # type: ignore[arg-type]
                    entity_id=rec.company_id if entity_type == "company" else rec.pair_id,
                    company_a_id=None if entity_type == "company" else rec.company_a_id,
                    company_b_id=None if entity_type == "company" else rec.company_b_id,
                    detector_name=self.DETECTOR_NAME,
                    anomaly_score=round(max_abs_z, 6),
                    is_anomaly=is_anom,
                    status="success",
                    reason=reason,
                    details={
                        "deviation_count": dev_count,
                        "max_abs_z_score": round(max_abs_z, 4),
                        "threshold": self.config.z_score_threshold,
                        "exceeded_features": [k for k, _ in exceeded_sorted],
                        "z_scores": z_scores,
                        "skipped_zero_std_features": skipped_zero_std,
                        "skipped_missing_features": missing_feats,
                    },
                )
            )

        return DetectorRunSummary(
            detector_name=self.DETECTOR_NAME,
            status="success",
            total_entities=len(records),
            valid_entities=valid_entities,
            anomalies_count=anomalies_count,
            message=(
                f"Z-score аналіз ({entity_type}) виконано на {valid_entities} записах "
                f"по {len(feature_stats)} ознаках: виявлено {anomalies_count} відхилень."
            ),
            results=results,
        )

    @classmethod
    def _build_insufficient_result(
        cls,
        rec,
        entity_type: str,
        reason: str,
        skipped_zero_std: List[str],
        skipped_low_n: List[str],
    ) -> AnomalyDetectionResult:
        return AnomalyDetectionResult(
            entity_type=entity_type,  # type: ignore[arg-type]
            entity_id=rec.company_id if entity_type == "company" else rec.pair_id,
            company_a_id=None if entity_type == "company" else rec.company_a_id,
            company_b_id=None if entity_type == "company" else rec.company_b_id,
            detector_name=cls.DETECTOR_NAME,
            anomaly_score=0.0,
            is_anomaly=False,
            status="insufficient_data",
            reason=reason,
            details={
                "skipped_zero_std_features": skipped_zero_std,
                "skipped_low_sample_features": skipped_low_n,
            },
        )

    def detect_companies(self, records: List[CompanyFeatureRecord]) -> DetectorRunSummary:
        """Виконує Z-score аналіз окремо для сукупності компаній."""
        return self._analyze_population(records, self.COMPANY_FEATURES, entity_type="company")

    def detect_pairs(self, pair_records: List[PairFeatureRecord]) -> DetectorRunSummary:
        """Виконує Z-score аналіз окремо для сукупності пар компаній."""
        return self._analyze_population(pair_records, self.PAIR_FEATURES, entity_type="company_pair")
