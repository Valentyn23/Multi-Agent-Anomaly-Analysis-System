"""Модель Mesa (`AnomalyAnalysisModel`) для керування життєвим циклом і консенсусом агентів."""

from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, Optional, Set, Tuple

import mesa

from src.agents.behavioral_agent import BehavioralAgent
from src.agents.context import AnalysisContext
from src.agents.fusion_agent import FusionAgent
from src.agents.graph_agent import GraphAgent
from src.agents.ml_agent import MLAgent
from src.agents.schemas import ConsensusEventRecord, OverallRunStatus
from src.agents.statistical_agent import StatisticalAgent

EntityKey = Tuple[str, Tuple[int, ...]]


class AnomalyAnalysisModel(mesa.Model):
    """Мультиагентна модель аналізу аномалій Prozorro на базі Mesa 3.x.

    Керує створенням та багатофазною детермінованою активацією п'яти агентів:
    1. Фаза 1 (аналітична): BehavioralAgent, MLAgent, StatisticalAgent, GraphAgent.
    2. Фаза 2 (первинне узгодження): FusionAgent (оцінка з урахуванням `trust_score`).
    3. Фаза 3 (консенсус / переперевірка, якщо виявлено розходження і дозволяє ліміт раундів):
       цільові аналітичні агенти виконують `reverify(...)` через Mesa `AgentSet`, після чого
       `FusionAgent` формує фінальне рішення.
    """

    def __init__(
        self,
        context: AnalysisContext,
        rng: Optional[int] = None,
    ) -> None:
        seed_val = rng if rng is not None else context.config.random_seed
        super().__init__(rng=seed_val)
        self.context = context

        self.behavioral_agent = BehavioralAgent(self, context)
        self.ml_agent = MLAgent(self, context)
        self.statistical_agent = StatisticalAgent(self, context)
        self.graph_agent = GraphAgent(self, context)
        self.fusion_agent = FusionAgent(self, context)

    def determine_overall_status(self) -> OverallRunStatus:
        """Обчислює підсумковий статус мультиагентного запуску."""
        analytical_reports = [
            rep
            for rep in self.context.agent_reports.values()
            if rep.agent_role == "analytical"
        ]
        fusion_report = self.context.agent_reports.get("fusion_agent")

        if not analytical_reports or (fusion_report and fusion_report.status == "failed"):
            return "failed"

        statuses = {rep.status for rep in analytical_reports}
        if statuses == {"failed"}:
            return "failed"
        if "failed" in statuses:
            return "partial"

        has_valid_fusion = any(r.status == "success" for r in self.context.fusion_results)
        if not has_valid_fusion or statuses == {"insufficient_data"}:
            return "insufficient_data"
        if "insufficient_data" in statuses:
            return "partial"
        return "completed"

    def step(self) -> None:
        """Виконує детермінований цикл взаємодії агентів та консенсус через Mesa `AgentSet`."""
        # Фаза 1: аналітичні агенти
        self.agents.select(lambda a: getattr(a, "agent_role", None) == "analytical").do("step")

        # Фаза 2: первинне узгодження в FusionAgent
        self.agents.select(lambda a: getattr(a, "agent_role", None) == "fusion").do("step")

        # Фаза 3: обмежені повторні перевірки при суттєвих розбіжностях (Consensus)
        seen_agent_entity: Set[Tuple[str, EntityKey]] = set()
        max_rounds = self.context.config.consensus.max_reverification_rounds

        while self.context.pending_reverification_requests:
            if self.context.reverification_round >= max_rounds:
                # Досягнуто ліміту повторних перевірок — журналюємо та зупиняємо цикл
                for req in self.context.pending_reverification_requests:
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
                            reverified_scores={},
                            resolved_status="skipped_limit",
                        )
                    )
                self.context.pending_reverification_requests = []
                break

            self.context.reverification_round += 1
            round_num = self.context.reverification_round

            keys_by_agent: Dict[str, Set[EntityKey]] = defaultdict(set)
            for req in self.context.pending_reverification_requests:
                ekey: EntityKey = (
                    ("company", (int(req.entity_id),))
                    if req.entity_type == "company" and req.entity_id is not None
                    else ("company_pair", (int(req.company_a_id or 0), int(req.company_b_id or 0)))
                )
                for agent_name in req.target_agents:
                    if (agent_name, ekey) not in seen_agent_entity:
                        seen_agent_entity.add((agent_name, ekey))
                        keys_by_agent[agent_name].add(ekey)

            if not keys_by_agent:
                self.context.pending_reverification_requests = []
                break

            # Активуємо цільових агентів через Mesa AgentSet для повторної перевірки
            for agent_name, target_keys in sorted(keys_by_agent.items()):
                self.agents.select(lambda a, n=agent_name: getattr(a, "agent_name", None) == n).do(
                    "reverify", target_keys, round_num
                )

            # Фіналізація рішення FusionAgent на основі повторних результатів
            self.context.activation_order.append("fusion_agent")
            self.fusion_agent.finalize_after_reverification()

        self.context.finished_at = datetime.now(timezone.utc)
