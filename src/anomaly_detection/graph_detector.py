"""Графовий детектор потенційно підозрілих моделей взаємодії компаній."""

from typing import Dict, List, Optional

from src.anomaly_detection.config import GraphDetectorConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult, DetectorRunSummary


class GraphAnomalyDetector:
    """Rule-based аналізатор графових та конкурентних патернів взаємодії.

    Враховує контекст історії участей (не накладає підозрілий статус лише
    через високу центральність або високий PageRank без підтверджувальних
    ознак координованої чи повторюваної взаємодії).
    """

    DETECTOR_NAME = "graph_detector"

    def __init__(self, config: Optional[GraphDetectorConfig] = None) -> None:
        self.config = config or GraphDetectorConfig()

    def _evaluate_company(self, rec: CompanyFeatureRecord) -> AnomalyDetectionResult:
        if rec.shared_affiliations_count < 1 and rec.total_participations < self.config.min_company_participations_for_repeat:
            return AnomalyDetectionResult(
                entity_type="company",
                entity_id=rec.company_id,
                detector_name=self.DETECTOR_NAME,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason=(
                    f"Недостатньо історії участей ({int(rec.total_participations)} < "
                    f"{self.config.min_company_participations_for_repeat}) для оцінки повторюваності зв'язків."
                ),
                details={
                    "edrpou": rec.edrpou,
                    "triggered_rules": [],
                    "total_participations": rec.total_participations,
                    "degree_centrality": rec.degree_centrality,
                },
            )

        triggered_rules: List[str] = []
        rule_descriptions: List[str] = []
        score = 0.0

        # Пряма афілійованість компанії: спільний телефон, email або контактна особа/керівник з іншою компанією
        if rec.shared_affiliations_count >= 1:
            triggered_rules.append("SHARED_CONTACT_OR_PERSON_AFFILIATION")
            rule_descriptions.append(
                f"спільний телефон, email або контактна особа/керівник з іншими компаніями ({int(rec.shared_affiliations_count)})"
            )
            score += 0.60

        # Великі активні постачальники на конкурентних ринках (>= 6 партнерів і >= 2.5 конкурента)
        # не повинні отримувати штраф за повторюваність лише через масштаб участей.
        is_broad_competitive_hub = (
            rec.co_bidding_neighbors_count >= 6
            and rec.avg_competitors >= 2.5
            and rec.shared_affiliations_count < 1
        )

        # Правило 6: висока повторюваність співпраці компанії з тими самими партнерами
        # Висока центральність без високої повторюваності або у широкому конкурентному ринку НЕ вважається аномалією
        if not is_broad_competitive_hub and rec.repeat_co_participation_rate >= self.config.min_repeat_rate:
            triggered_rules.append("HIGH_REPEAT_CO_PARTICIPATION")
            rule_descriptions.append(
                f"висока повторюваність участі з тими самими учасниками ({rec.repeat_co_participation_rate:.2%})"
            )
            score += 0.45
            if rec.repeat_co_participation_rate >= 0.8 and rec.total_participations >= 3:
                score += 0.15

        # Додаткова вага за щільні локальні зв'язки ЛИШЕ за умови вже наявної повторюваності
        if "HIGH_REPEAT_CO_PARTICIPATION" in triggered_rules and rec.co_bidding_neighbors_count <= 2 and rec.total_participations >= 3:
            triggered_rules.append("CONCENTRATED_PARTNER_CIRCLE")
            rule_descriptions.append(
                f"обмежене коло партнерів ({int(rec.co_bidding_neighbors_count)} сусід(а)) при {int(rec.total_participations)} участях"
            )
            score += 0.2

        score = round(min(1.0, score), 6)
        is_anom = score >= self.config.anomaly_score_threshold

        if is_anom:
            reason = (
                "Індикатор аномальної взаємодії компанії: " + "; ".join(rule_descriptions) + "."
            )
        else:
            reason = (
                "Графові показники компанії без ознак замкнутої повторюваної кооперації "
                f"(neighbors={int(rec.co_bidding_neighbors_count)}, degree={rec.degree_centrality:.3f})."
            )

        return AnomalyDetectionResult(
            entity_type="company",
            entity_id=rec.company_id,
            detector_name=self.DETECTOR_NAME,
            anomaly_score=score,
            is_anomaly=is_anom,
            status="success",
            reason=reason,
            details={
                "edrpou": rec.edrpou,
                "triggered_rules": triggered_rules,
                "metrics": {
                    "total_participations": rec.total_participations,
                    "repeat_co_participation_rate": rec.repeat_co_participation_rate,
                    "co_bidding_neighbors_count": rec.co_bidding_neighbors_count,
                    "degree_centrality": rec.degree_centrality,
                    "pagerank": rec.pagerank,
                    "shared_affiliations_count": rec.shared_affiliations_count,
                },
            },
        )

    def _evaluate_pair(
        self,
        pair: PairFeatureRecord,
        company_map: Dict[int, CompanyFeatureRecord],
    ) -> AnomalyDetectionResult:
        if pair.co_participation_count < 1:
            return AnomalyDetectionResult(
                entity_type="company_pair",
                entity_id=pair.pair_id,
                company_a_id=pair.company_a_id,
                company_b_id=pair.company_b_id,
                detector_name=self.DETECTOR_NAME,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason="Пара не має зафіксованих спільних участей.",
                details={"triggered_rules": []},
            )

        comp_a = company_map.get(pair.company_a_id)
        comp_b = company_map.get(pair.company_b_id)
        max_hist = max(
            comp_a.total_participations if comp_a else pair.co_participation_count,
            comp_b.total_participations if comp_b else pair.co_participation_count,
        )

        # Прямий однотендерний сигнал координації: спільний контакт/особа АБО
        # одночасний збіг синхронного подання ставок (<= 15 хв) та близьких цін (<= 3%)
        has_single_tender_collusion_signal = (pair.shared_contact_count >= 1) or (
            pair.sync_bid_count >= 1 and pair.avg_bid_price_diff_pct <= self.config.max_close_bid_diff_pct
        )

        # Якщо пара зустрілась лише 1 раз, немає прямих ознак координації і немає багаторазового перетину — недостатньо історії
        if (
            not has_single_tender_collusion_signal
            and pair.co_participation_count < self.config.min_co_participations
            and max_hist < self.config.min_company_participations_for_pair
        ):
            return AnomalyDetectionResult(
                entity_type="company_pair",
                entity_id=pair.pair_id,
                company_a_id=pair.company_a_id,
                company_b_id=pair.company_b_id,
                detector_name=self.DETECTOR_NAME,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason=(
                    f"Недостатньо спільних участей ({int(pair.co_participation_count)}) для виявлення сталого патерну взаємодії."
                ),
                details={"edrpou_a": pair.edrpou_a, "edrpou_b": pair.edrpou_b, "triggered_rules": []},
            )

        triggered_rules: List[str] = []
        rule_descriptions: List[str] = []
        score = 0.0

        # 1. Надмірно часта спільна участь з урахуванням відносної частки у вибірці
        if pair.co_participation_count >= self.config.min_co_participations and (
            pair.co_participation_rate >= 0.1 or pair.co_participation_count >= 5
        ):
            triggered_rules.append("FREQUENT_CO_PARTICIPATION")
            rule_descriptions.append(
                f"повторювана спільна участь ({int(pair.co_participation_count)} разів, Jaccard={pair.co_participation_rate:.2f})"
            )
            score += 0.25

        # 2. Висока частка спільних участей відносно загальної історії компаній
        if (
            pair.co_participation_count >= self.config.min_co_participations
            and pair.co_participation_rate >= self.config.min_pair_co_rate
        ):
            triggered_rules.append("HIGH_CO_PARTICIPATION_RATE")
            rule_descriptions.append(
                f"висока частка спільних закупівель ({pair.co_participation_rate:.2f} >= {self.config.min_pair_co_rate})"
            )
            score += 0.20

        # 3. Незвично мала різниця між ціновими пропозиціями
        if (
            (pair.co_participation_count >= self.config.min_co_participations or pair.sync_bid_count >= 1)
            and pair.avg_bid_price_diff_pct <= self.config.max_close_bid_diff_pct
        ):
            triggered_rules.append("CLOSE_BID_PRICES")
            rule_descriptions.append(
                f"близькі цінові пропозиції у спільних торгах (середня різниця {pair.avg_bid_price_diff_pct:.2f}%)"
            )
            score += 0.25

        # 4. Повторюваний розподіл перемог між двома компаніями
        if (
            pair.co_participation_count >= self.config.min_shared_wins_for_rotation
            and pair.win_share_a_in_shared > 0.0
            and pair.win_share_b_in_shared > 0.0
            and (pair.win_share_a_in_shared + pair.win_share_b_in_shared) >= 0.8
        ):
            triggered_rules.append("REPEATED_WIN_ROTATION")
            rule_descriptions.append(
                f"чергування перемог у спільних торгах (A={pair.win_share_a_in_shared:.2f}, B={pair.win_share_b_in_shared:.2f})"
            )
            score += 0.25

        # 5. Незвичайна кількість спільних сусідів
        if (
            pair.co_participation_count >= self.config.min_co_participations
            and pair.common_neighbors_count >= self.config.min_common_neighbors
        ):
            triggered_rules.append("COMMON_NEIGHBORS_CLUSTER")
            rule_descriptions.append(
                f"наявність спільних сусідів у мережі учасників ({int(pair.common_neighbors_count)})"
            )
            score += 0.15

        # 6. Прямий збіг контактних даних або спільної контактної особи/керівника у різних компаній-конкурентів
        if pair.shared_contact_count >= 1:
            triggered_rules.append("SHARED_CONTACT_POINT")
            rule_descriptions.append(
                f"спільні контактні дані або контактна особа/керівник (телефон/email/ПІБ, збігів: {int(pair.shared_contact_count)})"
            )
            score += 0.55

        # 7. Часова синхронність подання ставок у межах <= 15 хв у спільному лоті/тендері
        if pair.sync_bid_count >= 1:
            triggered_rules.append("SYNCHRONIZED_BID_SUBMISSION")
            rule_descriptions.append(
                f"синхронне подання ставок у межах <= 15 хв ({int(pair.sync_bid_count)} разів)"
            )
            score += 0.30 if pair.sync_bid_count >= 2 else 0.20

        score = round(min(1.0, score), 6)
        is_anom = score >= self.config.anomaly_score_threshold

        if is_anom:
            reason = (
                f"Потенційно підозрілий патерн взаємодії пари ({pair.edrpou_a}, {pair.edrpou_b}): "
                + "; ".join(rule_descriptions)
                + "."
            )
        else:
            reason = (
                f"Взаємодія пари ({pair.edrpou_a}, {pair.edrpou_b}) не перевищує порогу графових індикаторів "
                f"(спільних торгів: {int(pair.co_participation_count)})."
            )

        return AnomalyDetectionResult(
            entity_type="company_pair",
            entity_id=pair.pair_id,
            company_a_id=pair.company_a_id,
            company_b_id=pair.company_b_id,
            detector_name=self.DETECTOR_NAME,
            anomaly_score=score,
            is_anomaly=is_anom,
            status="success",
            reason=reason,
            details={
                "edrpou_a": pair.edrpou_a,
                "edrpou_b": pair.edrpou_b,
                "triggered_rules": triggered_rules,
                "metrics": {
                    "co_participation_count": pair.co_participation_count,
                    "co_participation_rate": pair.co_participation_rate,
                    "avg_shared_participants": pair.avg_shared_participants,
                    "avg_bid_price_diff_pct": pair.avg_bid_price_diff_pct,
                    "win_share_a_in_shared": pair.win_share_a_in_shared,
                    "win_share_b_in_shared": pair.win_share_b_in_shared,
                    "common_neighbors_count": pair.common_neighbors_count,
                    "shared_contact_count": pair.shared_contact_count,
                    "sync_bid_count": pair.sync_bid_count,
                },
            },
        )

    def detect(
        self,
        company_records: List[CompanyFeatureRecord],
        pair_records: List[PairFeatureRecord],
    ) -> DetectorRunSummary:
        """Оцінює графові та парні індикатори для компаній і релевантних пар."""
        if not company_records and not pair_records:
            return DetectorRunSummary(
                detector_name=self.DETECTOR_NAME,
                status="insufficient_data",
                total_entities=0,
                valid_entities=0,
                anomalies_count=0,
                message="Відсутні дані компаній та пар для графового аналізу.",
                results=[],
            )

        company_map = {rec.company_id: rec for rec in company_records}
        results: List[AnomalyDetectionResult] = []

        for rec in company_records:
            results.append(self._evaluate_company(rec))
        for pair in pair_records:
            results.append(self._evaluate_pair(pair, company_map))

        valid_entities = sum(1 for r in results if r.status == "success")
        anomalies_count = sum(1 for r in results if r.is_anomaly)
        overall_status = "success" if valid_entities > 0 else "insufficient_data"

        return DetectorRunSummary(
            detector_name=self.DETECTOR_NAME,
            status=overall_status,  # type: ignore[arg-type]
            total_entities=len(results),
            valid_entities=valid_entities,
            anomalies_count=anomalies_count,
            message=(
                f"Графовий детектор оцінив {len(company_records)} компаній та {len(pair_records)} пар: "
                f"виявлено {anomalies_count} індикаторів підозрілої взаємодії."
            ),
            results=results,
        )
