"""Статистичний агент (`StatisticalAgent`), що інтегрує Z-score детектор Етапу 7."""

from typing import Optional

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.statistical_detector import StatisticalAnomalyDetector


class StatisticalAgent(BaseAnalysisAgent):
    """Агент запуску та адаптації результатів `StatisticalAnomalyDetector` (Z-score)."""

    agent_name = "statistical_agent"
    agent_role = "analytical"

    def __init__(
        self,
        model: mesa.Model,
        context: AnalysisContext,
        detector: Optional[StatisticalAnomalyDetector] = None,
    ) -> None:
        super().__init__(model, context)
        self.detector = detector or StatisticalAnomalyDetector(config=context.detection_config.statistical)

    def _execute(self) -> AgentExecutionReport:
        comp_summary = self.detector.detect_companies(self.context.company_features)
        raw_results = list(comp_summary.results)
        valid_total = comp_summary.valid_entities
        anom_total = comp_summary.anomalies_count
        messages = [comp_summary.message]

        if self.context.config.include_statistical_pairs and self.context.pair_features:
            pair_summary = self.detector.detect_pairs(self.context.pair_features)
            raw_results.extend(pair_summary.results)
            valid_total += pair_summary.valid_entities
            anom_total += pair_summary.anomalies_count
            messages.append(pair_summary.message)

        adapted_results = self._retag_results(raw_results)
        self.context.agent_results[self.agent_name] = adapted_results

        agent_status = "completed" if valid_total > 0 else "insufficient_data"
        return AgentExecutionReport(
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            status=agent_status,
            total_entities=len(adapted_results),
            valid_entities=valid_total,
            anomalies_count=anom_total,
            message=" | ".join(messages),
        )
