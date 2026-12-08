"""Базовий клас агента Mesa для мультиагентної системи виявлення аномалій (Етап 8)."""

from abc import abstractmethod
from datetime import datetime, timezone
import logging
from typing import Iterable, List, Literal, Optional, Set, Tuple

import mesa

from src.agents.context import AnalysisContext
from src.agents.reputation import make_entity_key
from src.agents.schemas import AgentExecutionReport, AgentStatus
from src.anomaly_detection.schemas import AnomalyDetectionResult

logger = logging.getLogger(__name__)


class BaseAnalysisAgent(mesa.Agent):
    """Базовий агент на базі `mesa.Agent` із керуванням життєвим циклом, репутацією і статусами."""

    agent_name: str = "base_agent"
    agent_role: Literal["analytical", "fusion"] = "analytical"

    def __init__(self, model: mesa.Model, context: AnalysisContext) -> None:
        super().__init__(model)
        self.context = context
        self.status: AgentStatus = "pending"
        self.trust_score: float = (
            context.reputation_registry.get_trust(self.agent_name)
            if context.reputation_registry is not None
            else context.config.reputation.initial_trust_score
        )

    def _retag_results(
        self,
        results: Iterable[AnomalyDetectionResult],
        extra_details: Optional[dict] = None,
    ) -> List[AnomalyDetectionResult]:
        """Адаптує результати детектора Етапу 7 під назву поточного агента."""
        adapted = []
        for r in results:
            det = dict(r.details)
            if extra_details:
                det.update(extra_details)
            adapted.append(r.model_copy(update={"detector_name": self.agent_name, "details": det}))
        return adapted

    def _filter_results_by_keys(
        self,
        results: List[AnomalyDetectionResult],
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
    ) -> List[AnomalyDetectionResult]:
        return [r for r in results if make_entity_key(r) in target_keys]

    def reverify(
        self,
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
        round_number: int,
    ) -> List[AnomalyDetectionResult]:
        """Повторна перевірка спірних об'єктів (перевизначається в агентах за потреби)."""
        return []

    @abstractmethod
    def _execute(self) -> AgentExecutionReport:
        """Виконує аналітичну або агрегаційну функцію конкретного агента."""

    def step(self) -> None:
        """Метод активації Mesa: фіксує час, статус та ізолює можливі збої агента."""
        started_at = datetime.now(timezone.utc)
        self.status = "running"
        self.context.activation_order.append(self.agent_name)

        try:
            report = self._execute()
            report.started_at = started_at
            report.finished_at = datetime.now(timezone.utc)
            self.status = report.status
            self.context.agent_reports[self.agent_name] = report
        except Exception as exc:
            finished_at = datetime.now(timezone.utc)
            self.status = "failed"
            err_text = f"{type(exc).__name__}: {exc}"
            logger.exception("Помилка виконання агента %s", self.agent_name)
            self.context.agent_reports[self.agent_name] = AgentExecutionReport(
                agent_name=self.agent_name,
                agent_role=self.agent_role,
                status="failed",
                started_at=started_at,
                finished_at=finished_at,
                message=f"Збій під час виконання агента {self.agent_name}.",
                error_message=err_text[:500],
            )
