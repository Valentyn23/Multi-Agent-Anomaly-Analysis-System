"""Поведінковий агент (BehavioralAgent) для аналізу активності компаній."""

import math
from typing import List, Optional, Set, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.config import BehavioralAgentConfig
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.data_loader import CompanyFeatureRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult


class BehavioralAgent(BaseAnalysisAgent):
    """Rule-based агент оцінювання поведінкових характеристик компаній (Етап 6)."""

    agent_name = "behavioral_agent"
    agent_role = "analytical"

    USED_FEATURES = (
        "total_participations",
        "total_wins",
        "win_rate",
        "avg_competitors",
        "avg_tender_participants",
        "repeat_co_participation_rate",
    )

    def __init__(self, model: mesa.Model, context: AnalysisContext) -> None:
        super().__init__(model, context)

    def _evaluate_company(
        self,
        rec: CompanyFeatureRecord,
        cfg_override: Optional[BehavioralAgentConfig] = None,
    ) -> AnomalyDetectionResult:
        cfg = cfg_override or self.context.config.behavioral
        values = {col: float(getattr(rec, col)) for col in self.USED_FEATURES}

        if not all(math.isfinite(v) for v in values.values()):
            return AnomalyDetectionResult(
                entity_type="company",
                entity_id=rec.company_id,
                detector_name=self.agent_name,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason="Компанія містить пропущені або нескінченні поведінкові ознаки (NaN/Inf).",
                details={"edrpou": rec.edrpou, "indicators": [], "features": {}},
            )

        if rec.total_participations < cfg.min_participations:
            return AnomalyDetectionResult(
                entity_type="company",
                entity_id=rec.company_id,
                detector_name=self.agent_name,
                anomaly_score=0.0,
                is_anomaly=False,
                status="insufficient_data",
                reason=(
                    f"Недостатня історія участей ({int(rec.total_participations)} < {cfg.min_participations}) "
                    "для обґрунтованого поведінкового оцінювання."
                ),
                details={"edrpou": rec.edrpou, "indicators": [], "features": values},
            )

        indicators: List[str] = []
        descriptions: List[str] = []
        score = 0.0

        # 1. Незвично висока частка перемог за достатньої кількості участей
        if rec.win_rate >= cfg.high_win_rate_threshold:
            indicators.append("HIGH_WIN_RATE")
            descriptions.append(f"високий коефіцієнт перемог ({rec.win_rate:.2f} >= {cfg.high_win_rate_threshold})")
            score += 0.30

        # 2. Надмірно висока повторюваність участі з тими самими компаніями
        if rec.repeat_co_participation_rate >= cfg.high_repeat_rate_threshold:
            indicators.append("HIGH_REPEAT_CO_PARTICIPATION")
            descriptions.append(
                f"висока повторюваність участі з тими самими компаніями ({rec.repeat_co_participation_rate:.2f})"
            )
            score += 0.30

        # 3. Нетипово мала кількість конкурентів у закупівлях компанії
        if rec.avg_competitors <= cfg.low_competition_threshold:
            indicators.append("LOW_COMPETITION_TENDERS")
            descriptions.append(
                f"низька середня кількість конкурентів ({rec.avg_competitors:.2f} <= {cfg.low_competition_threshold})"
            )
            score += 0.25

        # 4. Незвичайне співвідношення кількості участей та перемог (домінування або роль технічного учасника)
        if rec.total_participations >= cfg.high_participation_volume_threshold and (
            rec.win_rate >= 0.70 or rec.win_rate <= 0.05
        ):
            indicators.append("PARTICIPATION_WIN_SKEW")
            descriptions.append(
                f"нетипове співвідношення участей ({int(rec.total_participations)}) та перемог ({int(rec.total_wins)})"
            )
            score += 0.25

        # 5. Повторювана співпраця в малочисельних торгах
        if rec.repeat_co_participation_rate >= 0.80 and rec.avg_tender_participants <= 2.5:
            indicators.append("CONCENTRATED_SMALL_GROUP_BIDDING")
            descriptions.append(
                f"переважна участь у малочисельних торгах (avg={rec.avg_tender_participants:.2f}) з повторюваними партнерами"
            )
            score += 0.20

        score = round(min(1.0, score), 6)
        is_anom = score >= cfg.anomaly_score_threshold

        if is_anom:
            reason = "Поведінкові індикатори нетипової активності: " + "; ".join(descriptions) + "."
        else:
            reason = (
                f"Поведінка компанії в межах типових значень (участей={int(rec.total_participations)}, "
                f"win_rate={rec.win_rate:.2f}, avg_competitors={rec.avg_competitors:.2f})."
            )

        return AnomalyDetectionResult(
            entity_type="company",
            entity_id=rec.company_id,
            detector_name=self.agent_name,
            anomaly_score=score,
            is_anomaly=is_anom,
            status="success",
            reason=reason,
            details={
                "edrpou": rec.edrpou,
                "indicators": indicators,
                "features": values,
            },
        )

    def _execute(self) -> AgentExecutionReport:
        records = self.context.company_features
        results = [self._evaluate_company(rec) for rec in records]
        self.context.agent_results[self.agent_name] = results

        valid_cnt = sum(1 for r in results if r.status == "success")
        anom_cnt = sum(1 for r in results if r.is_anomaly)
        status = "completed" if valid_cnt > 0 else "insufficient_data"

        return AgentExecutionReport(
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            status=status,
            total_entities=len(results),
            valid_entities=valid_cnt,
            anomalies_count=anom_cnt,
            message=(
                f"BehavioralAgent проаналізував {len(results)} компаній "
                f"(валідних={valid_cnt}, виявлено індикаторів={anom_cnt})."
            ),
        )

    def reverify(
        self,
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
        round_number: int,
    ) -> List[AnomalyDetectionResult]:
        """Повторна перевірка спірних компаній із підвищеною чутливістю порогів."""
        if self.status != "completed":
            return []
        cons = self.context.config.consensus
        base_cfg = self.context.config.behavioral
        sensitive_cfg = base_cfg.model_copy(
            update={
                "high_win_rate_threshold": min(base_cfg.high_win_rate_threshold, cons.behavioral_recheck_win_rate),
                "anomaly_score_threshold": min(base_cfg.anomaly_score_threshold, cons.behavioral_recheck_score_threshold),
            }
        )
        company_ids = {k[1][0] for k in target_keys if k[0] == "company"}
        selected = [rec for rec in self.context.company_features if rec.company_id in company_ids]
        rechecked = [self._evaluate_company(rec, cfg_override=sensitive_cfg) for rec in selected]
        tagged = self._retag_results(rechecked, extra_details={"reverification": True, "round": round_number})
        self.context.reverification_results.setdefault(round_number, {})[self.agent_name] = tagged
        return tagged
