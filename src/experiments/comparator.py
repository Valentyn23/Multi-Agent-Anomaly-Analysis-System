"""Модуль експериментального порівняння 6 підходів виявлення аномалій."""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import average_precision_score

from src.agents.config import MultiAgentConfig
from src.agents.context import AnalysisContext
from src.agents.model import AnomalyAnalysisModel
from src.agents.reputation import AgentReputationRegistry, EntityKey, FeedbackTarget
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord
from src.experiments.runner import ExperimentRunner
from src.experiments.schemas import (
    ApproachComparisonMetrics,
    ComparisonReport,
    EntityPrediction,
    ExperimentRunResult,
)


def _pred_entity_key(pred: EntityPrediction) -> Optional[EntityKey]:
    if pred.entity_type == "company" and pred.entity_id is not None:
        return ("company", (int(pred.entity_id),))
    if pred.entity_type == "company_pair" and pred.company_a_id is not None and pred.company_b_id is not None:
        a_id, b_id = sorted((int(pred.company_a_id), int(pred.company_b_id)))
        return ("company_pair", (a_id, b_id))
    return None


class ExperimentComparator:
    """Порівнює 6 конфігурацій на єдиній тестовій вибірці без витоку тестових міток."""

    def __init__(
        self,
        detection_config: Optional[AnomalyDetectionConfig] = None,
        agent_config: Optional[MultiAgentConfig] = None,
    ) -> None:
        self.detection_config = detection_config or AnomalyDetectionConfig()
        self.agent_config = agent_config or MultiAgentConfig()

    @staticmethod
    def _evaluate_predictions(
        label: str,
        run_res: ExperimentRunResult,
        ground_truth: Optional[Dict[EntityKey, bool]],
    ) -> ApproachComparisonMetrics:
        base_kwargs = {
            "approach_label": label,
            "mode": run_res.mode,
            "sub_mode": run_res.sub_mode,
            "runtime_seconds": run_res.runtime_seconds,
            "processed_entities": run_res.total_entities,
            "anomalies_detected": run_res.anomalies_detected,
            "reverification_count": run_res.reverification_count,
            "agent_failures_count": run_res.failed_detectors_count,
        }

        if not ground_truth:
            return ApproachComparisonMetrics(
                **base_kwargs,
                metrics_available=False,
                notes="Достовірна розмітка відсутня: метрики класифікації (Precision/Recall/F1/PR-AUC) не обчислювались.",
            )

        y_true: List[int] = []
        y_pred: List[int] = []
        y_scores: List[float] = []

        for pred in run_res.predictions:
            if pred.status != "success":
                continue
            ekey = _pred_entity_key(pred)
            if ekey is None or ekey not in ground_truth:
                continue
            y_true.append(1 if ground_truth[ekey] else 0)
            y_pred.append(1 if pred.is_anomaly else 0)
            y_scores.append(float(pred.score))

        if not y_true:
            return ApproachComparisonMetrics(
                **base_kwargs,
                metrics_available=False,
                notes="Жодна валідна сутність не збіглася з наданою розміткою.",
            )

        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        # PR-AUC можливий лише за наявності хоча б одного позитивного класу в оцінюваній підмножині
        pr_auc = float(average_precision_score(y_true, y_scores)) if any(y_true) else None

        return ApproachComparisonMetrics(
            **base_kwargs,
            metrics_available=True,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1_score=round(f1, 4),
            pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
            false_positives=fp,
            false_negatives=fn,
            true_positives=tp,
            true_negatives=tn,
            notes=f"Оцінено на {len(y_true)} розмічених сутностях.",
        )

    def calibrate_reputation_on_validation(
        self,
        val_companies: List[CompanyFeatureRecord],
        val_pairs: List[PairFeatureRecord],
        val_feedback: Dict[EntityKey, FeedbackTarget],
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
    ) -> AgentReputationRegistry:
        """Калібрує `trust_score` і адаптивні ваги виключно на окремій валідаційній вибірці (без витоку тестових даних)."""
        registry = AgentReputationRegistry(
            config=self.agent_config.reputation,
            initial_weights=self.agent_config.fusion.weights,
        )
        if not val_feedback:
            return registry

        val_ctx = AnalysisContext(
            company_features=val_companies,
            pair_features=val_pairs,
            train_company_features=train_companies,
            config=self.agent_config,
            detection_config=self.detection_config,
            reputation_registry=registry,
        )
        AnomalyAnalysisModel(context=val_ctx).step()
        registry.update_from_feedback(
            agent_results=val_ctx.agent_results,
            ground_truth=val_feedback,
            feedback_source="validation_calibration",
        )
        return registry

    def compare(
        self,
        test_companies: List[CompanyFeatureRecord],
        test_pairs: List[PairFeatureRecord],
        test_ground_truth: Optional[Dict[EntityKey, bool]] = None,
        val_companies: Optional[List[CompanyFeatureRecord]] = None,
        val_pairs: Optional[List[PairFeatureRecord]] = None,
        val_feedback: Optional[Dict[EntityKey, FeedbackTarget]] = None,
        train_companies: Optional[List[CompanyFeatureRecord]] = None,
        save_runs: bool = False,
    ) -> Tuple[ComparisonReport, List[ExperimentRunResult]]:
        """Запускає та порівнює всі 6 підходів на однаковій тестовій вибірці."""
        reputation_registry = AgentReputationRegistry(
            config=self.agent_config.reputation,
            initial_weights=self.agent_config.fusion.weights,
        )
        if val_companies is not None and val_feedback:
            reputation_registry = self.calibrate_reputation_on_validation(
                val_companies=val_companies,
                val_pairs=val_pairs or [],
                val_feedback=val_feedback,
                train_companies=train_companies,
            )

        runner = ExperimentRunner(
            detection_config=self.detection_config,
            agent_config=self.agent_config,
            reputation_registry=reputation_registry,
        )

        configs = [
            ("1. Isolation Forest", dict(mode="individual", detector="isolation_forest")),
            ("2. Graph Analysis", dict(mode="individual", detector="graph_detector")),
            ("3. One-Class SVM", dict(mode="individual", detector="one_class_svm")),
            ("4. Static Ensemble (Averaging)", dict(mode="static_ensemble", ensemble_method="averaging")),
            ("5. Static Ensemble (Voting)", dict(mode="static_ensemble", ensemble_method="voting")),
            ("6. Adaptive Multi-Agent (Mesa)", dict(mode="adaptive_mesa")),
        ]

        runs: List[ExperimentRunResult] = []
        metrics: List[ApproachComparisonMetrics] = []

        for label, params in configs:
            run_res = runner.run(
                companies=test_companies,
                pairs=test_pairs,
                train_companies=train_companies,
                save=save_runs,
                **params,  # type: ignore[arg-type]
            )
            runs.append(run_res)
            metrics.append(self._evaluate_predictions(label, run_res, test_ground_truth))

        limitations: List[str] = []
        if not test_ground_truth:
            limitations.append(
                "Відсутня достовірна розмітка (ground truth): наведено лише технічні та операційні метрики."
            )
        if val_feedback is None:
            limitations.append(
                "Без валідаційного зворотного зв'язку адаптивні ваги Mesa залишаються рівними початковій конфігурації."
            )
        if len(test_companies) < self.detection_config.isolation_forest.min_companies:
            limitations.append(
                f"Мала кількість компаній у вибірці ({len(test_companies)} < {self.detection_config.isolation_forest.min_companies}): ML та Z-score повертають insufficient_data."
            )

        report = ComparisonReport(
            compared_at=datetime.now(timezone.utc),
            dataset_entities_count=len(test_companies) + len(test_pairs),
            labeled_entities_count=len(test_ground_truth) if test_ground_truth else 0,
            has_ground_truth=bool(test_ground_truth),
            approaches=metrics,
            limitations=limitations,
        )
        return report, runs
