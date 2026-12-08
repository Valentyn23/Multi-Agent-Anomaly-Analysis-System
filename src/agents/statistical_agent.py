"""Статистичний агент (`StatisticalAgent`), що інтегрує Z-score детектор Етапу 7."""

from typing import List, Optional, Set, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.schemas import AnomalyDetectionResult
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
        if self.context.train_company_features is not None:
            self.detector.fit_companies(self.context.train_company_features)
            comp_summary = self.detector.predict_companies(self.context.company_features)
        else:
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

    def reverify(
        self,
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
        round_number: int,
    ) -> List[AnomalyDetectionResult]:
        """Повторна перевірка із чутливішим порогом Z-score."""
        if self.status != "completed":
            return []
        cons = self.context.config.consensus
        base_cfg = self.context.detection_config.statistical
        sensitive_cfg = base_cfg.model_copy(
            update={"z_score_threshold": min(base_cfg.z_score_threshold, cons.statistical_recheck_z_threshold)}
        )
        recheck_detector = StatisticalAnomalyDetector(config=sensitive_cfg)
        if self.context.train_company_features is not None:
            recheck_detector.fit_companies(self.context.train_company_features)
            raw = list(recheck_detector.predict_companies(self.context.company_features).results)
        else:
            raw = list(recheck_detector.detect_companies(self.context.company_features).results)

        has_pair_targets = any(k[0] == "company_pair" for k in target_keys)
        if self.context.pair_features and (self.context.config.include_statistical_pairs or has_pair_targets):
            raw.extend(recheck_detector.detect_pairs(self.context.pair_features).results)
        filtered = self._filter_results_by_keys(raw, target_keys)
        tagged = self._retag_results(filtered, extra_details={"reverification": True, "round": round_number})
        self.context.reverification_results.setdefault(round_number, {})[self.agent_name] = tagged
        return tagged
