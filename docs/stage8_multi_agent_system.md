# Етап 8. Адаптивна мультиагентна система аналізу аномалій на базі Mesa (`src/agents/`)

## 1. Призначення та архітектура

Мультиагентна підсистема реалізована на базі фреймворку **Mesa 3.5.4** (`mesa.Model`, `mesa.Agent`, `AgentSet`) та інтегрується з ознаками Етапу 6 і детекторами Етапу 7 без дублювання алгоритмів. У розширеній конфігурації система підтримує трифазний цикл: первинний аналіз, узгодження з адаптивними вагами довіри (`trust_score`) та обмежений консенсус-цикл повторної перевірки (`reverify(...)`).

```mermaid
flowchart LR
    DB["PostgreSQL: company_features, company_pair_features"] --> Loader["FeatureDataLoader"]
    Loader --> Ctx["AnalysisContext"]
    Rep["AgentReputationRegistry (trust_score & weights)"] <--> Ctx

    subgraph Mesa ["AnomalyAnalysisModel (Mesa AgentSet)"]
        direction TB
        subgraph Phase1 ["Фаза 1: Аналітичні агенти"]
            BA["BehavioralAgent"]
            MLA["MLAgent / IsolationForest"]
            SA["StatisticalAgent / Z-score"]
            GA["GraphAgent / GraphDetector"]
        end
        subgraph Phase2 ["Фаза 2: Первинне узгодження"]
            FA["FusionAgent (trust_score + weighted fusion)"]
        end
        subgraph Phase3 ["Фаза 3: Consensus & Reverification"]
            Check{"Суттєва розбіжність та round < max_rounds?"}
            Rev["Цільова reverify(...) через AgentSet"]
            FinalFA["Фінальний FusionAgent"]
        end
        Phase1 --> Phase2
        Phase2 --> Check
        Check -- Так --> Rev
        Rev --> FinalFA
    end

    Ctx <--> Phase1
    Ctx <--> Phase2
    Ctx <--> Phase3
    FinalFA --> Repo["AnomalyResultRepository"]
    Repo --> PG["PostgreSQL: analysis_runs, anomaly_detections, agent_reputation_history, consensus_events"]
```

## 2. Ролі п'яти агентів

1. **`BehavioralAgent`** (`behavioral_agent`) — незалежний rule-based аналіз поведінкових характеристик (`total_participations`, `total_wins`, `win_rate`, `avg_competitors`, `avg_tender_participants`, `repeat_co_participation_rate`) з урахуванням мінімальної історії участей (`min_participations = 3`). При повторній перевірці застосовує пом'якшений поріг перегляду (`behavioral_recheck_win_rate = 0.65`, `behavioral_recheck_score_threshold = 0.30`).
2. **`MLAgent`** (`isolation_forest_agent`) — використовує `IsolationForestDetector` Етапу 7, передає оцінки та чесно зберігає статус `insufficient_data` на малих вибірках. При `reverify(...)` перевіряє суперечливі об'єкти з підвищеною чутливістю (`ml_recheck_contamination = 0.15`).
3. **`StatisticalAgent`** (`statistical_agent`) — використовує `StatisticalAnomalyDetector` (Z-score) для компаній та, за конфігурацією, окремо для пар. При `reverify(...)` застосовує уточнений поріг (`statistical_recheck_z_threshold = 2.0`).
4. **`GraphAgent`** (`graph_agent`) — використовує `GraphAnomalyDetector` для компаній і релевантних пар компаній (`company_a_id < company_b_id`). При `reverify(...)` застосовує нижчі пороги чутливості (`graph_recheck_min_co_rate = 0.30`, `graph_recheck_score_threshold = 0.30`).
5. **`FusionAgent`** (`fusion_agent`) — об'єднує результати чотирьох аналітичних агентів, нормалізує шкали, застосовує адаптивні ваги та `trust_score`, виявляє суперечності між агентами та формує `fusion_score`, `agreement_ratio`, `risk_level`.

## 3. Механізм нормалізації та FusionAgent

Оскільки оцінки детекторів мають різні математичні шкали, `FusionAgent` приводить кожну валідну оцінку (`status == "success"`) до `[0.0, 1.0]`:

* **`behavioral_agent`** і **`graph_agent`**: вже нормовані у `[0.0, 1.0]` (`clip(score, 0, 1)`).
* **`statistical_agent`**: насичене лінійне масштабування $\min\left(1.0,\ \frac{\max |Z|}{Z_{\text{cap}}}\right)$, де $Z_{\text{cap}} = 5.0$ (поріг $2.5 \mapsto 0.50$).
* **`isolation_forest_agent`**: порогово-центрована сигмоїдна нормалізація $\sigma(-8 \cdot \text{decision\_function})$ (де межа рішення `0.0` $\mapsto 0.50$, що узгоджено з `OneClassSVM` та Z-score), із fallback на `min-max` при відсутності `decision_function`.

Підсумковий показник обчислюється **лише по валідних агентах** (агенти зі статусом `insufficient_data` або `failed` не входять до знаменника), з урахуванням базової/адаптивної ваги $w_i$ та репутації `trust_score` агента (`effective_weight = w_i * (0.5 + trust_score_i)`):

$$\text{fusion\_score} = \frac{\sum_{i \in \text{valid}} w^{\text{eff}}_i \cdot \tilde{s}_i}{\sum_{i \in \text{valid}} w^{\text{eff}}_i}, \qquad \text{agreement\_ratio} = \frac{\text{agents\_flagged}}{\text{agents\_available}}$$

Рівні ризику (за конфігурованими порогами `0.35` та `0.65`):
* `insufficient_data` — якщо `agents_available < min_valid_agents`;
* `low` (`< 0.35`), `medium` (`[0.35, 0.65)`), `high` (`>= 0.65`).

## 4. Динамічна репутація (`trust_score`) та адаптивні ваги

Модуль [`reputation.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/agents/reputation.py) реалізує `AgentReputationRegistry`:

* Початкові значення (`ReputationConfig`): `initial_trust_score = 0.5`, межі довіри `[0.1, 1.0]`, `learning_rate = 0.20`, межі нормованих ваг `[0.10, 0.60]`.
* **Принцип наукової коректності**: `trust_score` та ваги агентів оновлюються **виключно** методом `update_from_feedback(...)` за наявності перевіреного зворотного зв'язку (валідаційні чи експертні мітки `ground_truth`). За відсутності міток (`None` або порожній словник) репутація та ваги залишаються строго незмінними — агент ніколи не штрафується лише за незгоду з більшістю без підтвердження істини.
* Підтримується спеціалізований `type_trust_scores[(agent_name, anomaly_type)]` (окремий рівень довіри агента для конкретних типів аномалій) та повний журнал змін (`ReputationUpdateRecord`), що зберігається в таблицю `agent_reputation_history`.

## 5. Колективний консенсус (Consensus) і повторна перевірка (`reverify`)

* Коли між агентами для однієї сутності виникає суттєве розходження (наприклад, прикордонні значення або високий розкид нормалізованих оцінок при неповному консенсусі), `FusionAgent` формує `ConsensusRequest` із зазначенням цільових агентів.
* `AnomalyAnalysisModel.step()` виконує обмежену кількість раундів (`ConsensusConfig.max_reverification_rounds = 1`, діапазон `[0, 3]`) через Mesa `AgentSet`.
* Повторна перевірка (`reverify(target_keys, round_number)`) **не перезаписує** вихідні оцінки в `context.agent_results`: нові результати зберігаються окремо в `context.reverification_results[round_number]`.
* Захист від зациклення відстежує пару `(agent_name, entity_key)` у `seen_agent_entity`; при вичерпанні ліміту раундів фіксується подія зі статусом `skipped_limit`. Усі `ConsensusEventRecord` зберігаються в таблицю `consensus_events` PostgreSQL.

## 6. Схема збереження результатів у PostgreSQL

Таблиці, розширені та додані міграцією [`5df09d631b60_add_experiment_modes_reputation_history_.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/alembic/versions/5df09d631b60_add_experiment_modes_reputation_history_.py):

* **`analysis_runs`**: додано `execution_mode`, `sub_mode`, `reverification_count`, `failed_agents_count`, `runtime_seconds`.
* **`anomaly_detections`**: зберігає первинні оцінки аналітичних агентів, результати `reverify(...)` та підсумки `fusion_agent`.
* **`agent_reputation_history`**: історія змін `previous_trust_score` / `new_trust_score`, `previous_weight` / `new_weight`, `anomaly_type`, `feedback_source`, `reason`.
* **`consensus_events`**: зафіксовані суперечності між агентами, `initial_scores`, `reverified_scores`, `target_agents`, `round_number`, `resolved_status`.

## 7. Обробка помилок і статуси

* Статуси агентів: `pending`, `running`, `completed`, `insufficient_data`, `failed`.
* Кожен `step()` і `reverify()` ізольований блоком `try/except`: збій одного агента фіксується як `failed` і не зупиняє інші агенти.
* Загальний статус запуску: `completed`, `partial` (один з агентів `failed` або `insufficient_data`), `insufficient_data`, `failed`.

## 8. Приклади запуску та тести

```python
from src.agents import MultiAgentPipeline

pipeline = MultiAgentPipeline()
result = pipeline.run(save=True)
print(
    result.status,
    result.reverification_count,
    result.agent_trust_scores,
    result.adaptive_weights,
)
```

Запуск тестів:
```bash
./.venv/bin/pytest tests/test_stage8_multi_agent.py tests/test_stage9_experiments_and_adaptive_mesa.py -v
./.venv/bin/pytest -m "not live" -v
```

## 9. Відомі обмеження

* При малій вибірці в БД (наприклад, 11 компаній) `MLAgent` і `StatisticalAgent` повертають `insufficient_data`, тому `FusionAgent` спирається лише на `BehavioralAgent` та `GraphAgent` (загальний статус запуску `partial`).
* Без валідаційного або експертного зворотного зв'язку (`ground_truth`) `trust_score` та ваги не змінюються автоматично.
* Чисельні `fusion_score` та `risk_level` є дослідницькими індикаторами потенційної аномальності для подальшого експертного перегляду, а не доведенням змови чи порушення.
