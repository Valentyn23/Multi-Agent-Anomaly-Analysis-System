"""Агент машинного навчання (`MLAgent`), що інтегрує Isolation Forest Етапу 7."""

from typing import Optional

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.isolation_forest import IsolationForestDetector


class MLAgent(BaseAnalysisAgent):
    """Агент запуску та адаптації результатів `IsolationForestDetector` для Mesa."""

    agent_name = "isolation_forest_agent"
    agent_role = "analytical"

    def __init__(
        self,
        model: mesa.Model,
        context: AnalysisContext,
        detector: Optional[IsolationForestDetector] = None,
    ) -> None:
        super().__init__(model, context)
        self.detector = detector or IsolationForestDetector(config=context.detection_config.isolation_forest)

    def _execute(self) -> AgentExecutionReport:
        summary = self.detector.detect(self.context.company_features)
        self.context.agent_results[self.agent_name] = self._retag_results(summary.results)

        agent_status = "completed" if summary.status == "success" else "insufficient_data"
        return AgentExecutionReport(
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            status=agent_status,
            total_entities=summary.total_entities,
            valid_entities=summary.valid_entities,
            anomalies_count=summary.anomalies_count,
            message=summary.message,
        )
