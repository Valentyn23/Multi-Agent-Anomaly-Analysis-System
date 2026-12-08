"""Агент узгодження результатів (`FusionAgent`) із підтримкою адаптивних ваг і консенсусу."""

from collections import defaultdict
import math
from typing import Dict, List, Optional, Set, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.reputation import make_entity_key
from src.agents.schemas import (
    AgentExecutionReport,
    ConsensusEventRecord,
    ConsensusRequest,
    FusionEntityResult,
    RiskLevel,
)
from src.anomaly_detection.schemas import AnomalyDetectionResult

EntityKey = Tuple[str, Tuple[int, ...]]  # ("company", (company_id,)) або ("company_pair", (a_id, b_id))


class FusionAgent(BaseAnalysisAgent):
    """Узгоджує результати чотирьох аналітичних агентів, керує адаптивними вагами і консенсусом.

    Ключові функції:
    - групування оцінок окремо за компаніями (`company`) та канонічними парами (`company_a_id < company_b_id`);
    - нормалізація шкал кожного детектора до `[0.0, 1.0]`;
    - використання адаптивних ваг із `reputation_registry` (за наявності) або конфігурації;
    - виявлення суперечливих об'єктів та ініціація цільових повторних перевірок (Consensus);
    - формування остаточного `fusion_score`, `agreement_ratio`, `risk_level` та пояснення.
    """

    agent_name = "fusion_agent"
    agent_role = "fusion"

    def __init__(self, model: mesa.Model, context: AnalysisContext) -> None:
        super().__init__(model, context)

    def _active_weights(self) -> Dict[str, float]:
        if self.context.reputation_registry is not None:
            return self.context.reputation_registry.get_weights()
        return dict(self.context.config.fusion.weights)

    def _agent_trust_map(self) -> Dict[str, float]:
        return {
            getattr(a, "agent_name", ""): float(getattr(a, "trust_score", self.context.config.reputation.initial_trust_score))
            for a in self.model.agents
            if getattr(a, "agent_role", None) == "analytical"
        }

    @staticmethod
    def _infer_anomaly_type(entity_type: str, agent_map: Dict[str, AnomalyDetectionResult]) -> Optional[str]:
        """Визначає очікуваний профіль аномалії сутності для вибору релевантної довіри `type_trust_scores`."""
        if entity_type == "company_pair":
            return "collusion"
        graph_res = agent_map.get("graph_agent")
        if graph_res and graph_res.status == "success" and graph_res.is_anomaly:
            return "collusion"
        behav_res = agent_map.get("behavioral_agent")
        if behav_res and behav_res.status == "success" and behav_res.is_anomaly:
            return "behavioral"
        stat_res = agent_map.get("statistical_agent")
        if stat_res and stat_res.status == "success" and stat_res.is_anomaly:
            return "statistical"
        ml_res = agent_map.get("isolation_forest_agent")
        if ml_res and ml_res.status == "success" and ml_res.is_anomaly:
            return "ml_outlier"
        return None

    def _compute_ml_bounds(self, source_map: Dict[str, List[AnomalyDetectionResult]]) -> Tuple[float, float]:
        ml_results = source_map.get("isolation_forest_agent", [])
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
            dec_val = res.details.get("decision_function")
            if isinstance(dec_val, (int, float)) and math.isfinite(float(dec_val)):
                clamped = max(-30.0, min(30.0, 8.0 * float(dec_val)))
                return round(1.0 / (1.0 + math.exp(clamped)), 6)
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

    def _collect_effective_agent_map(
        self,
        include_reverification: bool,
    ) -> Tuple[Dict[EntityKey, Dict[str, AnomalyDetectionResult]], Dict[Tuple[int, int], int], Tuple[float, float]]:
        grouped: Dict[EntityKey, Dict[str, AnomalyDetectionResult]] = defaultdict(dict)
        pair_id_lookup: Dict[Tuple[int, int], int] = {}

        for agent_name, results in self.context.agent_results.items():
            for r in results:
                key = make_entity_key(r)
                if key is None:
                    continue
                grouped[key][agent_name] = r
                if key[0] == "company_pair" and r.entity_id is not None:
                    pair_id_lookup[key[1]] = int(r.entity_id)  # type: ignore[index]

        ml_bounds = self._compute_ml_bounds(self.context.agent_results)

        if include_reverification and self.context.reverification_results:
            for round_num in sorted(self.context.reverification_results.keys()):
                round_map = self.context.reverification_results[round_num]
                for agent_name, rev_results in round_map.items():
                    for r in rev_results:
                        key = make_entity_key(r)
                        if key is not None and r.status == "success":
                            grouped[key][agent_name] = r

        return grouped, pair_id_lookup, ml_bounds

    def _aggregate_entities(
        self,
        include_reverification: bool,
    ) -> Tuple[List[FusionEntityResult], List[ConsensusRequest]]:
        fusion_cfg = self.context.config.fusion
        weights = self._active_weights()
        fallback_trusts = self._agent_trust_map()
        grouped, pair_id_lookup, ml_bounds = self._collect_effective_agent_map(include_reverification)

        failed_agents = [
            name
            for name, rep in self.context.agent_reports.items()
            if rep.agent_role == "analytical" and rep.status == "failed"
        ]

        ordered_keys = sorted(grouped.keys(), key=lambda k: (0 if k[0] == "company" else 1, k[1]))
        fusion_results: List[FusionEntityResult] = []
        disputed_requests: List[ConsensusRequest] = []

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
            non_flagged_names: List[str] = []
            reverified_agents: List[str] = []

            inferred_type = self._infer_anomaly_type(entity_type, agent_map)
            applied_trusts: Dict[str, float] = {}
            effective_weights: Dict[str, float] = {}

            for agent_name, res in agent_map.items():
                agent_statuses[agent_name] = res.status
                if res.details.get("reverification"):
                    reverified_agents.append(agent_name)
                if res.status == "success":
                    agents_available += 1
                    norm = self.normalize_score(agent_name, res, ml_bounds)
                    normalized_scores[agent_name] = norm
                    base_w = max(0.0, float(weights.get(agent_name, 1.0)))
                    if self.context.reputation_registry is not None:
                        trust_val = float(self.context.reputation_registry.get_trust(agent_name, inferred_type))
                    else:
                        trust_val = float(fallback_trusts.get(agent_name, 0.5))
                    eff_w = base_w * (0.5 + trust_val)
                    applied_trusts[agent_name] = round(trust_val, 6)
                    effective_weights[agent_name] = round(eff_w, 6)
                    weighted_sum += eff_w * norm
                    weight_total += eff_w
                    if res.is_anomaly:
                        agents_flagged += 1
                        flagged_names.append(agent_name)
                    else:
                        non_flagged_names.append(agent_name)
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
                            "active_weights": weights,
                            "risk_level": "insufficient_data",
                            "agreement_ratio": 0.0,
                        },
                    )
                )
                continue

            fusion_score = (weighted_sum / weight_total) if weight_total > 0.0 else (sum(normalized_scores.values()) / agents_available)
            fusion_score = round(min(1.0, max(0.0, fusion_score)), 6)
            agreement_ratio = round(agents_flagged / agents_available, 6)
            risk_level = self._classify_risk(fusion_score)
            is_anom = risk_level in ("medium", "high")

            # Перевірка наявності істотних розбіжностей між валідними агентами (спірний об'єкт)
            if (
                not include_reverification
                and self.context.config.consensus.enabled
                and agents_available >= 2
                and 0 < agents_flagged < agents_available
                and non_flagged_names
            ):
                disputed_requests.append(
                    ConsensusRequest(
                        entity_type=entity_type,  # type: ignore[arg-type]
                        entity_id=entity_id,
                        company_a_id=comp_a_id,
                        company_b_id=comp_b_id,
                        round_number=self.context.reverification_round + 1,
                        trigger_reason=(
                            f"Розходження між агентами: виявили {sorted(flagged_names)}, "
                            f"не виявили {sorted(non_flagged_names)} (agreement={agreement_ratio:.2f})."
                        ),
                        target_agents=sorted(non_flagged_names),
                        initial_scores=dict(normalized_scores),
                    )
                )

            reverify_note = (
                f" Повторно перевірено агентами: {', '.join(sorted(reverified_agents))}."
                if reverified_agents
                else ""
            )
            if flagged_names:
                reason = (
                    f"Узгоджена оцінка індикаторів: рівень={risk_level}, fusion_score={fusion_score:.3f}, "
                    f"узгодженість={agents_flagged}/{agents_available} ({agreement_ratio:.2f}). "
                    f"Відхилення зафіксували: {', '.join(sorted(flagged_names))}.{reverify_note}"
                )
            else:
                reason = (
                    f"Потенційних індикаторів аномальності не виявлено: рівень={risk_level}, "
                    f"fusion_score={fusion_score:.3f}, оцінено агентами: {agents_available}.{reverify_note}"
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
                        "active_weights": weights,
                        "effective_weights": effective_weights,
                        "applied_trust_scores": applied_trusts,
                        "inferred_anomaly_type": inferred_type,
                        "reverified_agents": sorted(reverified_agents),
                    },
                )
            )

        return fusion_results, disputed_requests

    def finalize_after_reverification(self) -> AgentExecutionReport:
        """Фіналізує `fusion_results` та журналює результати повторних перевірок."""
        fusion_results, next_disputed = self._aggregate_entities(include_reverification=True)
        self.context.fusion_results = fusion_results

        lookup: Dict[EntityKey, FusionEntityResult] = {}
        for fr in fusion_results:
            if fr.entity_type == "company" and fr.entity_id is not None:
                lookup[("company", (fr.entity_id,))] = fr
            elif fr.entity_type == "company_pair" and fr.company_a_id is not None and fr.company_b_id is not None:
                lookup[("company_pair", (fr.company_a_id, fr.company_b_id))] = fr

        for req in self.context.pending_reverification_requests:
            key: EntityKey = (
                ("company", (int(req.entity_id),))
                if req.entity_type == "company" and req.entity_id is not None
                else ("company_pair", (int(req.company_a_id or 0), int(req.company_b_id or 0)))
            )
            final_res = lookup.get(key)
            self.context.consensus_events.append(
                ConsensusEventRecord(
                    entity_type=req.entity_type,
                    entity_id=req.entity_id,
                    company_a_id=req.company_a_id,
                    company_b_id=req.company_b_id,
                    round_number=req.round_number,
                    trigger_reason=req.trigger_reason,
                    target_agents=req.target_agents,
                    initial_scores=req.initial_scores,
                    reverified_scores=final_res.normalized_scores if final_res else {},
                    resolved_status="reverified",
                )
            )

        if (
            self.context.config.consensus.enabled
            and self.context.reverification_round < self.context.config.consensus.max_reverification_rounds
            and next_disputed
        ):
            self.context.pending_reverification_requests = [
                req.model_copy(update={"round_number": self.context.reverification_round + 1})
                for req in next_disputed
            ]
        else:
            self.context.pending_reverification_requests = []

        valid_cnt = sum(1 for r in fusion_results if r.status == "success")
        anom_cnt = sum(1 for r in fusion_results if r.is_anomaly)
        status = "completed" if valid_cnt > 0 else "insufficient_data"
        report = AgentExecutionReport(
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            status=status,
            total_entities=len(fusion_results),
            valid_entities=valid_cnt,
            anomalies_count=anom_cnt,
            message=(
                f"FusionAgent (з консенсусом) сформував {len(fusion_results)} оцінок "
                f"(валідних={valid_cnt}, підвищений/середній ризик={anom_cnt}, "
                f"повторних перевірок={len(self.context.consensus_events)})."
            ),
        )
        self.context.agent_reports[self.agent_name] = report
        return report

    def _execute(self) -> AgentExecutionReport:
        include_rev = bool(self.context.reverification_results)
        fusion_results, disputed_requests = self._aggregate_entities(include_reverification=include_rev)
        self.context.fusion_results = fusion_results

        if (
            self.context.config.consensus.enabled
            and self.context.reverification_round < self.context.config.consensus.max_reverification_rounds
            and disputed_requests
        ):
            self.context.pending_reverification_requests = disputed_requests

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
