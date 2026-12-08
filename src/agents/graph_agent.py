"""Графовий агент (`GraphAgent`), що інтегрує `GraphAnomalyDetector` Етапу 7."""

from typing import List, Optional, Set, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.graph_detector import GraphAnomalyDetector
from src.anomaly_detection.schemas import AnomalyDetectionResult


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

    def reverify(
        self,
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
        round_number: int,
    ) -> List[AnomalyDetectionResult]:
        """Повторна перевірка графових індикаторів із більш чутливими порогами."""
        if self.status != "completed":
            return []
        cons = self.context.config.consensus
        base_cfg = self.context.detection_config.graph
        sensitive_cfg = base_cfg.model_copy(
            update={
                "min_pair_co_rate": min(base_cfg.min_pair_co_rate, cons.graph_recheck_min_co_rate),
                "anomaly_score_threshold": min(base_cfg.anomaly_score_threshold, cons.graph_recheck_score_threshold),
            }
        )
        summary = GraphAnomalyDetector(config=sensitive_cfg).detect(
            self.context.company_features,
            self.context.pair_features,
        )
        filtered = self._filter_results_by_keys(summary.results, target_keys)
        tagged = self._retag_results(filtered, extra_details={"reverification": True, "round": round_number})
        self.context.reverification_results.setdefault(round_number, {})[self.agent_name] = tagged
        return tagged
