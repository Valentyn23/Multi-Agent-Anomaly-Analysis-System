"""Графовий агент (`GraphAgent`), що інтегрує `GraphAnomalyDetector` Етапу 7."""

from typing import Optional

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.graph_detector import GraphAnomalyDetector


class GraphAgent(BaseAnalysisAgent):
    """Агент аналізу графових та парних індикаторів на базі `GraphAnomalyDetector`."""

    agent_name = "graph_agent"
    agent_role = "analytical"

    def __init__(
        self,
        model: mesa.Model,
        context: AnalysisContext,
        detector: Optional[GraphAnomalyDetector] = None,
    ) -> None:
        super().__init__(model, context)
        self.detector = detector or GraphAnomalyDetector(config=context.detection_config.graph)

    def _execute(self) -> AgentExecutionReport:
        summary = self.detector.detect(
            self.context.company_features,
            self.context.pair_features,
        )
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
