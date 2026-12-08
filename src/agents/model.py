"""Модель Mesa (`AnomalyAnalysisModel`) для керування життєвим циклом п'яти агентів."""

from datetime import datetime, timezone
from typing import Optional

import mesa

from src.agents.behavioral_agent import BehavioralAgent
from src.agents.context import AnalysisContext
from src.agents.fusion_agent import FusionAgent
from src.agents.graph_agent import GraphAgent
from src.agents.ml_agent import MLAgent
from src.agents.schemas import OverallRunStatus
from src.agents.statistical_agent import StatisticalAgent


class AnomalyAnalysisModel(mesa.Model):
    """Мультиагентна модель аналізу аномалій Prozorro на базі Mesa 3.x.

    Керує створенням і детермінованою двоетапною активацією п'яти агентів:
    1. Фаза 1 (аналітична): BehavioralAgent, MLAgent, StatisticalAgent, GraphAgent.
    2. Фаза 2 (узгодження): FusionAgent (після завершення всіх аналітичних агентів).
    """

    def __init__(
        self,
        context: AnalysisContext,
        rng: Optional[int] = None,
    ) -> None:
        seed_val = rng if rng is not None else context.config.random_seed
        super().__init__(rng=seed_val)
        self.context = context

        # Детерміноване створення агентів (реєструються у self.agents автоматично у Mesa 3.x)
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
        """Виконує повний цикл взаємодії агентів через Mesa `AgentSet`."""
        # Фаза 1: аналітичні агенти
        self.agents.select(lambda a: getattr(a, "agent_role", None) == "analytical").do("step")

        # Фаза 2: агент узгодження (після завершення всіх доступних аналітичних агентів)
        self.agents.select(lambda a: getattr(a, "agent_role", None) == "fusion").do("step")

        self.context.finished_at = datetime.now(timezone.utc)
