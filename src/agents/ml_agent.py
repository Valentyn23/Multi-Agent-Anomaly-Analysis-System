"""Агент машинного навчання (`MLAgent`), що інтегрує Isolation Forest Етапу 7."""

from typing import List, Optional, Set, Tuple

import mesa

from src.agents.base_agent import BaseAnalysisAgent
from src.agents.context import AnalysisContext
from src.agents.schemas import AgentExecutionReport
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.schemas import AnomalyDetectionResult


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
        if self.context.train_company_features is not None:
            self.detector.fit(self.context.train_company_features)
            summary = self.detector.predict(self.context.company_features)
        else:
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

    def reverify(
        self,
        target_keys: Set[Tuple[str, Tuple[int, ...]]],
        round_number: int,
    ) -> List[AnomalyDetectionResult]:
        """Повторна перевірка ML-агентом із підвищеним порогом чутливості contamination."""
        if self.status != "completed":
            return []
        cons = self.context.config.consensus
        base_cfg = self.context.detection_config.isolation_forest
        recheck_cfg = base_cfg.model_copy(
            update={"contamination": max(float(base_cfg.contamination) if isinstance(base_cfg.contamination, float) else 0.1, cons.ml_recheck_contamination)}
        )
        recheck_detector = IsolationForestDetector(config=recheck_cfg)
        if self.context.train_company_features is not None:
            recheck_detector.fit(self.context.train_company_features)
            summary = recheck_detector.predict(self.context.company_features)
        else:
            summary = recheck_detector.detect(self.context.company_features)
        filtered = self._filter_results_by_keys(summary.results, target_keys)
        tagged = self._retag_results(filtered, extra_details={"reverification": True, "round": round_number})
        self.context.reverification_results.setdefault(round_number, {})[self.agent_name] = tagged
        return tagged
