"""Базовий клас агента Mesa для мультиагентної системи виявлення аномалій (Етап 8)."""

from abc import abstractmethod
from datetime import datetime, timezone
import logging
from typing import Iterable, List, Literal

import mesa

from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport, AgentStatus
from src.anomaly_detection.schemas import AnomalyDetectionResult

logger = logging.getLogger(__name__)


class BaseAnalysisAgent(mesa.Agent):
    """Базовий агент на базі `mesa.Agent` із керуванням життєвим циклом і статусами."""

    agent_name: str = "base_agent"
    agent_role: Literal["analytical", "fusion"] = "analytical"

    def __init__(self, model: mesa.Model, context: AnalysisContext) -> None:
        super().__init__(model)
        self.context = context
        self.status: AgentStatus = "pending"

    def _retag_results(self, results: Iterable[AnomalyDetectionResult]) -> List[AnomalyDetectionResult]:
        """Адаптує результати детектора Етапу 7 під назву поточного агента."""
        return [
            r.model_copy(update={"detector_name": self.agent_name, "details": dict(r.details)})
            for r in results
        ]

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
