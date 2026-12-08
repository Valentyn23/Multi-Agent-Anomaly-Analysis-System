"""Динамічна репутація (`trust_score`) та адаптивні ваги аналітичних агентів Mesa."""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Union

from src.agents.config import ReputationConfig
from src.agents.schemas import ReputationUpdateRecord
from src.anomaly_detection.schemas import AnomalyDetectionResult

FeedbackTarget = Union[bool, Tuple[bool, str]]  # is_anomaly або (is_anomaly, anomaly_type)
EntityKey = Tuple[str, Tuple[int, ...]]  # ("company", (cid,)) або ("company_pair", (a_id, b_id))


def make_entity_key(res: AnomalyDetectionResult) -> Optional[EntityKey]:
    """Формує канонічний ключ сутності для зіставлення з достовірною розміткою."""
    if res.entity_type == "company" and res.entity_id is not None:
        return ("company", (int(res.entity_id),))
    if res.entity_type == "company_pair" and res.company_a_id is not None and res.company_b_id is not None:
        a_id, b_id = sorted((int(res.company_a_id), int(res.company_b_id)))
        return ("company_pair", (a_id, b_id))
    return None


class AgentReputationRegistry:
    """Зберігає та оновлює `trust_score`, ваги та історію змін репутації агентів.

    Ключовий принцип: оновлення відбувається ЛИШЕ на основі достовірного зворотного
    зв'язку (verified labels / експертна оцінка). За відсутності зворотного зв'язку
    репутація та ваги залишаються строго незмінними.
    """

    DEFAULT_AGENTS = (
        "behavioral_agent",
        "isolation_forest_agent",
        "statistical_agent",
        "graph_agent",
    )

    def __init__(
        self,
        config: Optional[ReputationConfig] = None,
        initial_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.config = config or ReputationConfig()
        self.trust_scores: Dict[str, float] = {
            name: float(self.config.initial_trust_score) for name in self.DEFAULT_AGENTS
        }
        self.type_trust_scores: Dict[Tuple[str, str], float] = {}
        self.weights: Dict[str, float] = self._normalize_weights(
            initial_weights or {name: 1.0 / len(self.DEFAULT_AGENTS) for name in self.DEFAULT_AGENTS}
        )
        self.history: List[ReputationUpdateRecord] = []
        self._persisted_history_count: int = 0

    def get_unpersisted_history(self) -> List[ReputationUpdateRecord]:
        """Повертає лише ще не збережені в БД записи змін репутації (уникає дублювання між запусками)."""
        return list(self.history[self._persisted_history_count :])

    def mark_history_persisted(self, total_count: Optional[int] = None) -> None:
        """Позначає записи історії репутації як збережені після успішного коміту в PostgreSQL."""
        self._persisted_history_count = len(self.history) if total_count is None else min(len(self.history), total_count)

    def _clamp_trust(self, value: float) -> float:
        return round(min(self.config.max_trust_score, max(self.config.min_trust_score, value)), 6)

    def _normalize_weights(self, raw_weights: Dict[str, float]) -> Dict[str, float]:
        clipped = {
            k: min(self.config.max_weight, max(self.config.min_weight, float(v)))
            for k, v in raw_weights.items()
        }
        total = sum(clipped.values())
        if total <= 0:
            n = len(clipped) or 1
            return {k: round(1.0 / n, 6) for k in clipped}
        return {k: round(v / total, 6) for k, v in clipped.items()}

    def get_trust(self, agent_name: str, anomaly_type: Optional[str] = None) -> float:
        if anomaly_type and (agent_name, anomaly_type) in self.type_trust_scores:
            return self.type_trust_scores[(agent_name, anomaly_type)]
        return self.trust_scores.get(agent_name, self.config.initial_trust_score)

    def get_weights(self) -> Dict[str, float]:
        return dict(self.weights)

    def update_from_feedback(
        self,
        agent_results: Dict[str, List[AnomalyDetectionResult]],
        ground_truth: Optional[Dict[EntityKey, FeedbackTarget]],
        feedback_source: str = "verified_labels",
    ) -> List[ReputationUpdateRecord]:
        """Оновлює репутацію та адаптивні ваги ЛИШЕ за наявності достовірної розмітки."""
        if not ground_truth:
            return []

        updates: List[ReputationUpdateRecord] = []
        now = datetime.now(timezone.utc)
        lr = self.config.learning_rate

        # Нормалізуємо ground_truth до {key: (bool, optional_type)}
        normalized_gt: Dict[EntityKey, Tuple[bool, Optional[str]]] = {}
        for k, v in ground_truth.items():
            if isinstance(v, tuple):
                normalized_gt[k] = (bool(v[0]), str(v[1]))
            else:
                normalized_gt[k] = (bool(v), None)

        old_trust_scores = dict(self.trust_scores)
        old_weights = dict(self.weights)
        new_trust_map = dict(self.trust_scores)
        updated_reasons: Dict[str, Tuple[str, Optional[str]]] = {}

        for agent_name in self.DEFAULT_AGENTS:
            results = agent_results.get(agent_name, [])
            tp = fp = fn = tn = 0
            per_type_stats: Dict[str, List[int]] = {}  # type -> [tp, fp, fn, tn]

            for res in results:
                if res.status != "success":
                    continue
                ekey = make_entity_key(res)
                if ekey is None or ekey not in normalized_gt:
                    continue
                y_true, a_type = normalized_gt[ekey]
                y_pred = bool(res.is_anomaly)

                if y_true and y_pred:
                    tp += 1
                    idx = 0
                elif not y_true and y_pred:
                    fp += 1
                    idx = 1
                elif y_true and not y_pred:
                    fn += 1
                    idx = 2
                else:
                    tn += 1
                    idx = 3

                if a_type:
                    per_type_stats.setdefault(a_type, [0, 0, 0, 0])[idx] += 1

            evaluated = tp + fp + fn + tn
            if evaluated == 0:
                continue

            # Збалансована емпірична метрика: коли є позитивні випадки, використовуємо F1 + частку точності
            if (2 * tp + fp + fn) > 0:
                f1 = (2.0 * tp) / (2.0 * tp + fp + fn)
                acc = (tp + tn) / evaluated
                empirical = 0.7 * f1 + 0.3 * acc
            else:
                empirical = tn / evaluated

            prev_trust = self.trust_scores[agent_name]
            new_trust = self._clamp_trust((1.0 - lr) * prev_trust + lr * empirical)
            new_trust_map[agent_name] = new_trust
            updated_reasons[agent_name] = (
                f"Оновлення за {evaluated} перевіреними мітками: TP={tp}, FP={fp}, FN={fn}, TN={tn}, score={empirical:.3f}",
                None,
            )

            # Профільна довіра за типом аномалій
            for a_type, (t_tp, t_fp, t_fn, t_tn) in per_type_stats.items():
                t_eval = t_tp + t_fp + t_fn + t_tn
                if t_eval == 0:
                    continue
                t_emp = ((2.0 * t_tp) / (2.0 * t_tp + t_fp + t_fn)) if (2 * t_tp + t_fp + t_fn) > 0 else (t_tn / t_eval)
                prev_t_trust = self.get_trust(agent_name, a_type)
                self.type_trust_scores[(agent_name, a_type)] = self._clamp_trust(
                    (1.0 - lr) * prev_t_trust + lr * t_emp
                )

        if not updated_reasons:
            return []

        self.trust_scores = new_trust_map
        self.weights = self._normalize_weights(self.trust_scores)

        for agent_name, (reason_txt, a_type) in updated_reasons.items():
            rec = ReputationUpdateRecord(
                agent_name=agent_name,
                anomaly_type=a_type,
                previous_trust_score=old_trust_scores[agent_name],
                new_trust_score=self.trust_scores[agent_name],
                previous_weight=old_weights[agent_name],
                new_weight=self.weights[agent_name],
                feedback_source=feedback_source,
                reason=reason_txt,
                created_at=now,
            )
            updates.append(rec)
            self.history.append(rec)

        return updates
