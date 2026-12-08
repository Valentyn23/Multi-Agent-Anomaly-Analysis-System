# Stage 9.1 — Отчёт о техническом аудите и проверке корректности адаптивной мультиагентной системы

## 1. Проведённый аудит и проверенные компоненты

В рамках Stage 9.1 проведён комплексный технический, математический и экспериментальный аудит следующих подсистем:

* **Мультиагентная система Mesa (`src/agents/`)**:
  * [`reputation.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/reputation.py) (`AgentReputationRegistry`);
  * [`fusion_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/fusion_agent.py) (`FusionAgent`);
  * [`model.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/model.py) (`AnomalyAnalysisModel`);
  * [`base_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/base_agent.py), [`behavioral_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/behavioral_agent.py), [`ml_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/ml_agent.py), [`statistical_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/statistical_agent.py), [`graph_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/graph_agent.py), [`context.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/context.py), [`pipeline.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/pipeline.py).
* **Детекторы аномалий (`src/anomaly_detection/`)**:
  * [`isolation_forest.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/isolation_forest.py);
  * [`one_class_svm.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/one_class_svm.py);
  * [`statistical_detector.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/statistical_detector.py);
  * [`graph_detector.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/graph_detector.py).
* **Экспериментальный модуль (`src/experiments/`)**:
  * [`schemas.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/experiments/schemas.py), [`static_ensemble.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/experiments/static_ensemble.py), [`runner.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/experiments/runner.py), [`comparator.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/experiments/comparator.py).
* **Хранилище и миграции PostgreSQL**:
  * [`anomaly.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/database/models/anomaly.py) (`AnalysisRun`, `AnomalyDetection`, `AgentReputationHistory`, `ConsensusEvent`), [`result_repository.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/result_repository.py), миграция Alembic `5df09d631b60`.

---

## 2. Обнаруженные проблемы

1. **`trust_score` и `type_trust_scores` не участвовали в вычислениях `FusionAgent`**:
   `FusionAgent._aggregate_entities()` брал только нормализованные веса `reputation_registry.get_weights()`, а `trust_score` и словарь `type_trust_scores` не запрашивались при вычислении `fusion_score`. Фактически `type_trust_scores` был исключительно инфраструктурной заготовкой.
2. **Трансдуктивная утечка статистики в `StandardScaler` и ML/Z-score детекторах при экспериментальном сравнении**:
   `IsolationForestDetector.detect()`, `OneClassSVMDetector.detect()` и `StatisticalAnomalyDetector` всегда вызывали `.fit_transform()` / расчёт `mean` и `std` на той же выборке, которую оценивали. В `ExperimentComparator` отсутствовал отдельный `train`-сплит, из-за чего скейлеры и границы моделей обучались на тестовой выборке.
3. **Искажение однородных нормальных выборок batch-зависимой `min-max` нормализацией Isolation Forest**:
   При использовании `(raw - s_min) / (s_max - s_min)` по текущему батчу даже на выборке без аномалий наиболее правая нормальная компания получала `normalized_score = 1.0`, создавая искусственный перекос в `FusionAgent` и `StaticEnsemble (Averaging)`.
4. **Пробелы в `reverify()` и многораундовом консенсусе**:
   * в `BehavioralAgent.reverify()` отсутствовала проверка `if self.status != "completed"`;
   * `StatisticalAgent.reverify()` безусловно запускал `detect_pairs()` даже при `include_statistical_pairs=False`;
   * `FusionAgent.finalize_after_reverification()` сбрасывал `pending_reverification_requests = []`, не позволяя использовать `max_reverification_rounds > 1`.
5. **Дублирование записей `agent_reputation_history` в PostgreSQL при повторных запусках**:
   `MultiAgentPipeline.run_with_context()` при каждом запуске с `save=True` повторно сохранял весь список `reputation_registry.history` без отслеживания уже сохранённых записей.
6. **Расхождение `AnalysisRun.total_anomalies_detected` в PostgreSQL**:
   `AnomalyResultRepository.save_run_in_session()` суммировал `is_anomaly` по всем промежуточным строкам детекторов/агентов, из-за чего `AnalysisRun.total_anomalies_detected` в БД не совпадал с итоговым числом аномальных сущностей (`MultiAgentRunResult.total_anomalies_detected` / `ExperimentRunResult.anomalies_detected`).

---

## 3. Выполненные исправления и их обоснование

| Проблема | Исправление | Обоснование |
|---|---|---|
| Игнорирование `trust_score` и `type_trust_scores` в `FusionAgent` | Добавлены `_infer_anomaly_type()`, `_agent_trust_map()`, учёт `effective_weight = base_weight * (0.5 + trust_val)` в [`fusion_agent.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/fusion_agent.py) и фиксация в `details` | При `trust=0.5` (без feedback) множитель равен `1.0` (обратная совместимость), а после калибровки профильная довіра и `trust_score` реально сдвигают решения `FusionAgent` |
| Утечка `test` в `Scaler` / ML / Z-score | Реализованы `fit()` / `predict()` в `IsolationForestDetector`, `OneClassSVMDetector` и `fit_companies()` / `predict_companies()` в `StatisticalAnomalyDetector`; добавлен `train_companies` в `AnalysisContext`, `StaticEnsembleRunner`, `ExperimentRunner` и `ExperimentComparator` | Сохранена обратная совместимость `.detect()` для unsupervised-работы на БД без сплита и гарантирована полная изоляция `test` в экспериментах |
| Перекос `min-max` нормализации IF | В `FusionAgent.normalize_score` и `StaticEnsembleRunner.normalize_score` внедрена порогово-центрированная сигмоида `1 / (1 + exp(8 * decision_function))` при наличии `decision_function` (с fallback на `min-max`) | На границе `decision_function = 0` оценка равна `0.50` (согласовано с `OneClassSVM` и порогом `Z=2.5/5.0`), а нормальный шум не растягивается до `1.0` |
| Неточности `reverify()` и лимита раундов | Добавлена проверка `status != "completed"` в `BehavioralAgent.reverify`, проверка `include_statistical_pairs` в `StatisticalAgent.reverify`, поддержка `train_company_features` в `MLAgent`/`StatisticalAgent`, передача остаточных споров при `max_reverification_rounds > 1` в `FusionAgent` | Исключён повторный запуск упавших агентов, устранено лишнее обучение на `test` во время `reverify`, корректно работают 1+ раундов |
| Дублирование `agent_reputation_history` | В `AgentReputationRegistry` добавлен счётчик `_persisted_history_count` + `get_unpersisted_history()` / `mark_history_persisted()`; `MultiAgentPipeline` сохраняет только новые записи после `session.commit()` | Повторные запуски без нового feedback больше не создают дубликаты истории репутации в PostgreSQL |
| Несоответствие `total_anomalies_detected` в `AnalysisRun` | В `MultiAgentPipeline` и `ExperimentRunner._persist_non_mesa_run` поля `total_entities_analyzed` и `total_anomalies_detected` `AnalysisRun` приводятся к числу итоговых решений (`fusion_results` / `predictions`) | Обеспечена консистентность между объектом результата в Python и записью в `analysis_runs` |

---

## 4. Проверка механизма адаптивности (Реально действующие vs Инфраструктурные элементы)

* **Реально действующие адаптивные механизмы (подтверждено тестами `test_01_02`, `test_03`):**
  1. `AgentReputationRegistry.update_from_feedback(agent_results, ground_truth)` — обновляет `trust_score` (ограничение `[0.1, 1.0]`), `weights` (`[0.10, 0.60]`, нормировка суммы в `1.0`) и `type_trust_scores` **исключительно** при наличии проверенных меток `ground_truth`. При `ground_truth=None/{}` не меняется ни один параметр.
  2. `FusionAgent` — реально использует `base_weight * (0.5 + trust_val)`, где `trust_val = reputation_registry.get_trust(agent_name, inferred_type)`. В тесте `test_03` изменение `trust_score` и `type_trust_scores` (при неизменных входных оценках агентов) изменило итоговый `fusion_score` пограничной компании.
  3. Интерактивная калибровка на validation в `ExperimentComparator` и контролируемом эксперименте снизила вес шумного `isolation_forest_agent` (`0.2267`) относительно `statistical_agent` и `graph_agent` (`0.2621`), устранив ложные срабатывания при итоговой оценке.
* **Инфраструктурные / вспомогательные элементы (честно обозначено):**
  1. При отсутствии разметки в текущей БД Prozorro (`test_ground_truth=None`, `val_feedback=None`) адаптивная репутация остаётся в стартовом состоянии (`0.5`), и система функционирует на начальных весах и механизме консенсуса.
  2. Автоматического онлайн-переобучения гиперпараметров детекторов (деревьев IF или ядра SVM) из обратной связи пользователей не выполняется (меняются веса доверия к агентам и пороги `reverify`).

---

## 5. Проверка механизма консенсуса

* **Условие срабатывания (`FusionAgent._aggregate_entities`)**: консенсус запускается при `consensus.enabled=True`, `agents_available >= 2` и наличии расхождения (`0 < agents_flagged < agents_available`), т.е. часть валидных агентов зафиксировала индикатор аномалии, а часть — нет.
* **Безопасная интерпретация**: согласие агентов формирует расчётный `agreement_ratio` и категорию риска (`low` / `medium` / `high`) с формулировкой «потенційні індикатори / потребує перевірки», без автоматического признания компании виновной.
* **Журналирование**: каждое событие фиксируется как `ConsensusEventRecord` (`entity_type`, `initial_scores`, `reverified_scores`, `target_agents`, `round_number`, `resolved_status = "reverified" | "skipped_limit"`) и сохраняется в таблицу `consensus_events`.

---

## 6. Проверка повторной верификации (`reverify()`)

* **Не является дубликатом первого шага**: каждый аналитический агент при `reverify()` применяет отдельные параметры повышенной чувствительности (`behavioral_recheck_win_rate = 0.65`, `ml_recheck_contamination = 0.15`, `statistical_recheck_z_threshold = 2.0`, `graph_recheck_min_co_rate = 0.30`).
* **Изоляция исходных данных**: первоначальные оценки в `context.agent_results` **не перезаписываются**; результаты перепроверки сохраняются в `context.reverification_results[round_number]`.
* **Защита и сбои**: `seen_agent_entity` исключает зацикливание; `max_reverification_rounds` жёстко ограничивает раунды (при достижении лимита события пишутся как `skipped_limit`); упавшие агенты (`status == "failed"`) или агенты с `insufficient_data` пропускают `reverify()`.

---

## 7. Результаты проверки ML-детекторов

* **Отсутствие утечки данных (`test_06_07`)**:
  * Идентификаторы (`company_id`, `edrpou`, `name`) исключены из `CANDIDATE_FEATURES` и `COMPANY_FEATURES`.
  * В режиме `fit(train)` + `predict(test)` `OneClassSVMDetector`, `IsolationForestDetector` и `StatisticalAnomalyDetector` обучают `StandardScaler`, `medians`, `feature_stds`, модели и `mean/std` исключительно на `train`. Добавление экстремального выброса в тестовый батч не изменяет оценку соседнего тестового объекта (`score_a == score_b`).
* **Нормализация оценок (`test_08`)**:
  * Замена батчевого `min-max` на пороговую сигмоиду от `decision_function` (для `IsolationForest` и `OneClassSVM` в точке границы `0.0 -> 0.50`, для `StatisticalAgent` `|Z|=2.5/5.0 -> 0.50`) сделала шкалы сопоставимыми и устранила завышение оценки до `1.0` на однородных нормальных выборках.

---

## 8. Результаты экспериментального сравнения

### 8.1. Текущие реальные данные Prozorro (`11` компаний, `2` пары, `ground_truth=None`)
* Все 6 режимов выполнились без сбоев:
  * `1. Isolation Forest`: `status=insufficient_data`, `processed=11`, `anomalies=0`, `metrics_available=False`.
  * `2. Graph Analysis`: `status=completed`, `processed=13`, `anomalies=3`, `metrics_available=False`.
  * `3. One-Class SVM`: `status=insufficient_data`, `processed=11`, `anomalies=0`, `metrics_available=False`.
  * `4. Static Ensemble (Averaging)`: `status=partial`, `processed=13`, `anomalies=3`, `metrics_available=False`.
  * `5. Static Ensemble (Voting)`: `status=partial`, `processed=13`, `anomalies=3`, `metrics_available=False`.
  * `6. Adaptive Multi-Agent (Mesa)`: `status=partial`, `processed=13`, `anomalies=3`, `rev=0`, `metrics_available=False`.
* **Вывод**: на малой реальной выборке без разметки система честно возвращает `metrics_available=False` (`None` для Precision/Recall/F1/PR-AUC) и переходит в `partial` при нехватке данных у ML/Z-score.

### 8.2. Контролируемый синтетический эксперимент (`train=42`, `val=35`, `test=35`, `random_seed=42`, непересекающиеся `company_id`)

| Подхід | Precision | Recall | F1-score | PR-AUC | FP | FN | Reverification | Runtime (s) |
|---|---|---|---|---|---|---|---|---|
| 1. Isolation Forest | 0.2727 | 1.0000 | 0.4286 | 1.0000 | 8 | 0 | 0 | 0.1681 |
| 2. Graph Analysis | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 | 0.0005 |
| 3. One-Class SVM | 0.1000 | 0.3333 | 0.1538 | 0.4773 | 9 | 2 | 0 | 0.0039 |
| 4. Static Ensemble (Averaging) | 0.4444 | 1.0000 | 0.6154 | 1.0000 | 5 | 0 | 0 | 0.1652 |
| 5. Static Ensemble (Voting) | 0.4000 | 1.0000 | 0.5714 | 0.7000 | 6 | 0 | 0 | 0.1645 |
| **6. Adaptive Multi-Agent (Mesa)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0** | **0** | **9** | **0.1684** |

> [!WARNING]
> Данные метрики получены на контролируемом синтетическом сценарии для проверки корректности механизмов сравнения, адаптации и консенсуса. Они **не являются** доказательством эффективности на реальных закупках Prozorro при отсутствии крупного размеченного датасета.

---

## 9. Результаты тестирования и проверки БД

* **Полный оффлайн-набор тестов (`./.venv/bin/pytest -m "not live" -v`)**: **111 passed, 2 deselected** (92 исходных теста Stage 1–8 + 12 тестов Stage 9 + 7 новых тестов аудита [`test_stage9_1_audit_verification.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/tests/test_stage9_1_audit_verification.py)).
* **Alembic (`./.venv/bin/alembic current` & `check`)**: ревизия `5df09d631b60 (head)`, расхождений ORM-моделей со схемой PostgreSQL нет (`No new upgrade operations detected`).

---

## 10. Оставшиеся ограничения системы

1. **Малый объём текущих данных в PostgreSQL (`11` компаний, `2` пары)** и отсутствие экспертной разметки (`ground_truth`), из-за чего в текущем локальном датасете ML/Z-score алгоритмы уходят в `insufficient_data`.
2. **Несбалансированность отдельных unsupervised-порогов (например, `OneClassSVM(nu=0.1)`)** при обучении на чистом `train`-сплите может приводить к повышенному числу ложных срабатываний на уровне одиночного детектора — именно это компенсируется репутационными весами в `Adaptive Mesa`.
3. **Зависимость обновления `trust_score` от внешнего источника обратной связи**: при эксплуатации без разметки репутация остается статической (что является сознательным ограничением против смещения подтверждения).

---

## 11. Заключение о готовности к Stage 10

Все критические замечания аудита Stage 9.1 устранены, реальное влияние `trust_score`, `type_trust_scores` и `reverify()` подтверждено тестами, утечка данных и дублирование записей в PostgreSQL исключены, все 111 оффлайн-тестов проходят. **Система технически и архитектурно готова к переходу на следующий этап (Stage 10 — разработка REST API / сервисного слоя).**
