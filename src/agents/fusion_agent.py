"""Агент узгодження результатів (`FusionAgent`) для мультиагентної системи Mesa."""

from collections import defaultdict
from typing import Dict, List, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport, FusionEntityResult, RiskLevel
from src.anomaly_detection.schemas import AnomalyDetectionResult

EntityKey = Tuple[str, Tuple[int, ...]]  # ("company", (company_id,)) або ("company_pair", (a_id, b_id))


class FusionAgent(BaseAnalysisAgent):
    """Узгоджує результати чотирьох аналітичних агентів без повторного запуску алгоритмів.

    Ключові функції:
    - групування оцінок окремо за компаніями (`company`) та канонічними парами (`company_a_id < company_b_id`);
    - індивідуальна нормалізація шкал кожного детектора до діапазону `[0.0, 1.0]`;
    - зважене агрегування лише валідних агентів (`status == 'success'`), без включення `insufficient_data` чи `failed` у знаменник;
    - розрахунок `agreement_ratio`, `fusion_score`, `risk_level` та прозоре пояснення рішення.
    """

    agent_name = "fusion_agent"
    agent_role = "fusion"

    def __init__(self, model: mesa.Model, context: AnalysisContext) -> None:
        super().__init__(model, context)

    def _compute_ml_bounds(self) -> Tuple[float, float]:
        """Знаходить min та max оцінок `isolation_forest_agent` серед валідних результатів для min-max нормалізації."""
        ml_results = self.context.agent_results.get("isolation_forest_agent", [])
        valid_scores = [r.anomaly_score for r in ml_results if r.status == "success"]
        if not valid_scores:
            return 0.0, 0.0
        return min(valid_scores), max(valid_scores)

    def normalize_score(
        self,
        agent_name: str,
        res: AnomalyDetectionResult,
        ml_bounds: Tuple[float, float],
    ) -> float:
        """Приводить сиру оцінку конкретного агента до спільного діапазону `[0.0, 1.0]`."""
        raw = float(res.anomaly_score)
        if agent_name in ("behavioral_agent", "graph_agent"):
            return round(min(1.0, max(0.0, raw)), 6)

        if agent_name == "statistical_agent":
            cap = self.context.config.fusion.z_score_saturation_cap
            return round(min(1.0, max(0.0, raw / cap)), 6)

        if agent_name == "isolation_forest_agent":
            s_min, s_max = ml_bounds
            if s_max > s_min:
                scaled = (raw - s_min) / (s_max - s_min)
                return round(min(1.0, max(0.0, scaled)), 6)
            return 1.0 if res.is_anomaly else 0.0

        return round(min(1.0, max(0.0, raw)), 6)

    def _classify_risk(self, fusion_score: float) -> RiskLevel:
        cfg = self.context.config.fusion
        if fusion_score >= cfg.high_risk_threshold:
            return "high"
        if fusion_score >= cfg.medium_risk_threshold:
            return "medium"
        return "low"

    def _execute(self) -> AgentExecutionReport:
        fusion_cfg = self.context.config.fusion
        ml_bounds = self._compute_ml_bounds()

        # Групування результатів за сутністю
        grouped: Dict[EntityKey, Dict[str, AnomalyDetectionResult]] = defaultdict(dict)
        pair_id_lookup: Dict[Tuple[int, int], int] = {}

        for agent_name, results in self.context.agent_results.items():
            for r in results:
                if r.entity_type == "company" and r.entity_id is not None:
                    key: EntityKey = ("company", (int(r.entity_id),))
                    grouped[key][agent_name] = r
                elif (
                    r.entity_type == "company_pair"
                    and r.company_a_id is not None
                    and r.company_b_id is not None
                ):
                    a_id, b_id = sorted((int(r.company_a_id), int(r.company_b_id)))
                    key = ("company_pair", (a_id, b_id))
                    grouped[key][agent_name] = r
                    if r.entity_id is not None:
                        pair_id_lookup[(a_id, b_id)] = int(r.entity_id)

        # Додаємо індикатор агентів, які завершилися помилкою (якщо вони взагалі не записали результати)
        failed_agents = [
            name
            for name, rep in self.context.agent_reports.items()
            if rep.agent_role == "analytical" and rep.status == "failed"
        ]

        ordered_keys = sorted(grouped.keys(), key=lambda k: (0 if k[0] == "company" else 1, k[1]))
        fusion_results: List[FusionEntityResult] = []

        for entity_type, ids_tuple in ordered_keys:
            agent_map = grouped[(entity_type, ids_tuple)]
            normalized_scores: Dict[str, float] = {}
            agent_statuses: Dict[str, str] = {}
            weighted_sum = 0.0
            weight_total = 0.0
            agents_available = 0
            agents_flagged = 0
            agents_insufficient = 0
            flagged_names: List[str] = []

            for agent_name, res in agent_map.items():
                agent_statuses[agent_name] = res.status
                if res.status == "success":
                    agents_available += 1
                    norm = self.normalize_score(agent_name, res, ml_bounds)
                    normalized_scores[agent_name] = norm
                    weight = max(0.0, float(fusion_cfg.weights.get(agent_name, 1.0)))
                    weighted_sum += weight * norm
                    weight_total += weight
                    if res.is_anomaly:
                        agents_flagged += 1
                        flagged_names.append(agent_name)
                elif res.status == "insufficient_data":
                    agents_insufficient += 1

            for fname in failed_agents:
                agent_statuses.setdefault(fname, "failed")

            entity_id = ids_tuple[0] if entity_type == "company" else pair_id_lookup.get(ids_tuple)  # type: ignore[arg-type]
            comp_a_id = None if entity_type == "company" else ids_tuple[0]
            comp_b_id = None if entity_type == "company" else ids_tuple[1]

            if agents_available < fusion_cfg.min_valid_agents:
                fusion_results.append(
                    FusionEntityResult(
                        entity_type=entity_type,  # type: ignore[arg-type]
                        entity_id=entity_id,
                        company_a_id=comp_a_id,
                        company_b_id=comp_b_id,
                        fusion_score=0.0,
                        risk_level="insufficient_data",
                        is_anomaly=False,
                        status="insufficient_data",
                        agents_available=agents_available,
                        agents_flagged=0,
                        agents_insufficient=agents_insufficient,
                        agreement_ratio=0.0,
                        normalized_scores=normalized_scores,
                        agent_statuses=agent_statuses,
                        reason=(
                            f"Недостатньо валідних результатів агентів ({agents_available} < {fusion_cfg.min_valid_agents}) "
                            "для формування узгодженої оцінки."
                        ),
                        details={
                            "normalized_scores": normalized_scores,
                            "agent_statuses": agent_statuses,
                            "risk_level": "insufficient_data",
                            "agreement_ratio": 0.0,
                        },
                    )
                )
                continue

            if weight_total > 0.0:
                fusion_score = weighted_sum / weight_total
            else:
                fusion_score = sum(normalized_scores.values()) / agents_available
            fusion_score = round(min(1.0, max(0.0, fusion_score)), 6)

            agreement_ratio = round(agents_flagged / agents_available, 6)
            risk_level = self._classify_risk(fusion_score)
            is_anom = risk_level in ("medium", "high")

            if flagged_names:
                reason = (
                    f"Узгоджена оцінка індикаторів: рівень={risk_level}, fusion_score={fusion_score:.3f}, "
                    f"узгодженість={agents_flagged}/{agents_available} ({agreement_ratio:.2f}). "
                    f"Відхилення зафіксували: {', '.join(sorted(flagged_names))}."
                )
            else:
                reason = (
                    f"Потенційних індикаторів аномальності не виявлено: рівень={risk_level}, "
                    f"fusion_score={fusion_score:.3f}, оцінено агентами: {agents_available}."
                )

            fusion_results.append(
                FusionEntityResult(
                    entity_type=entity_type,  # type: ignore[arg-type]
                    entity_id=entity_id,
                    company_a_id=comp_a_id,
                    company_b_id=comp_b_id,
                    fusion_score=fusion_score,
                    risk_level=risk_level,
                    is_anomaly=is_anom,
                    status="success",
                    agents_available=agents_available,
                    agents_flagged=agents_flagged,
                    agents_insufficient=agents_insufficient,
                    agreement_ratio=agreement_ratio,
                    normalized_scores=normalized_scores,
                    agent_statuses=agent_statuses,
                    reason=reason,
                    details={
                        "risk_level": risk_level,
                        "agreement_ratio": agreement_ratio,
                        "agents_available": agents_available,
                        "agents_flagged": agents_flagged,
                        "agents_insufficient": agents_insufficient,
                        "normalized_scores": normalized_scores,
                        "agent_statuses": agent_statuses,
                    },
                )
            )

        self.context.fusion_results = fusion_results

        valid_cnt = sum(1 for r in fusion_results if r.status == "success")
        anom_cnt = sum(1 for r in fusion_results if r.is_anomaly)
        status = "completed" if valid_cnt > 0 else "insufficient_data"

        return AgentExecutionReport(
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            status=status,
            total_entities=len(fusion_results),
            valid_entities=valid_cnt,
            anomalies_count=anom_cnt,
            message=(
                f"FusionAgent сформував {len(fusion_results)} підсумкових оцінок "
                f"(валідних={valid_cnt}, підвищений/середній ризик={anom_cnt})."
            ),
        )
