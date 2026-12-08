# Етап 8. Мультиагентна система аналізу аномалій на базі Mesa (`src/agents/`)

## 1. Призначення та архітектура

Мультиагентна підсистема реалізована на базі фреймворку **Mesa 3.x** (`mesa.Model`, `mesa.Agent`, `AgentSet`) та інтегрується з ознаками Етапу 6 і детекторами Етапу 7 без дублювання алгоритмів.

```mermaid
flowchart LR
    DB[(PostgreSQL: company_features, company_pair_features)] --> Loader[FeatureDataLoader]
    Loader --> Ctx[AnalysisContext]
    subgraph Mesa ["AnomalyAnalysisModel (Mesa AgentSet)"]
        direction TB
        subgraph Phase1 ["Фаза 1: Аналітичні агенти"]
            BA[BehavioralAgent]
            MLA[MLAgent / IsolationForest]
            SA[StatisticalAgent / Z-score]
            GA[GraphAgent / GraphDetector]
        end
        subgraph Phase2 ["Фаза 2: Узгодження"]
            FA[FusionAgent]
        end
        Phase1 --> Phase2
    end
    Ctx <--> Phase1
    Ctx <--> Phase2
    FA --> Repo[AnomalyResultRepository]
    Repo --> PG[(PostgreSQL: analysis_runs, anomaly_detections)]
```

## 2. Ролі п'яти агентів

1. **`BehavioralAgent`** (`behavioral_agent`) — незалежний rule-based аналіз поведінкових характеристик (`total_participations`, `total_wins`, `win_rate`, `avg_competitors`, `avg_tender_participants`, `repeat_co_participation_rate`) з урахуванням мінімальної історії участей (`min_participations = 3`).
2. **`MLAgent`** (`isolation_forest_agent`) — використовує `IsolationForestDetector` Етапу 7, передає оцінки та чесно зберігає статус `insufficient_data` на малих вибірках.
3. **`StatisticalAgent`** (`statistical_agent`) — використовує `StatisticalAnomalyDetector` (Z-score) для компаній та, за конфігурацією, окремо для пар.
4. **`GraphAgent`** (`graph_agent`) — використовує `GraphAnomalyDetector` для компаній і релевантних пар компаній (`company_a_id < company_b_id`).
5. **`FusionAgent`** (`fusion_agent`) — об'єднує результати чотирьох аналітичних агентів після завершення Фази 1, нормалізує шкали, обчислює `fusion_score`, `agreement_ratio` та `risk_level`.

## 3. Механізм нормалізації та FusionAgent

Оскільки оцінки детекторів мають різні математичні шкали, `FusionAgent` приводить кожну валідну оцінку (`status == "success"`) до `[0.0, 1.0]`:

* **`behavioral_agent`** і **`graph_agent`**: вже нормовані у `[0.0, 1.0]` (`clip(score, 0, 1)`).
* **`statistical_agent`**: насичене лінійне масштабування $\min\left(1.0,\ \frac{\max |Z|}{Z_{\text{cap}}}\right)$, де $Z_{\text{cap}} = 5.0$ (поріг $2.5 \mapsto 0.50$).
* **`isolation_forest_agent`**: відносне `min-max` масштабування `-score_samples` у межах поточного запуску.

Підсумковий показник обчислюється **лише по валідних агентах** (агенти зі статусом `insufficient_data` або `failed` не входять до знаменника):

$$\text{fusion\_score} = \frac{\sum_{i \in \text{valid}} w_i \cdot \tilde{s}_i}{\sum_{i \in \text{valid}} w_i}, \qquad \text{agreement\_ratio} = \frac{\text{agents\_flagged}}{\text{agents\_available}}$$

Рівні ризику (за конфігурованими порогами `0.35` та `0.65`):
* `insufficient_data` — якщо `agents_available < min_valid_agents`;
* `low` (`< 0.35`), `medium` (`[0.35, 0.65)`), `high` (`>= 0.65`).

## 4. Обробка помилок і статуси

* Статуси агентів: `pending`, `running`, `completed`, `insufficient_data`, `failed`.
* Кожен `step()` ізольований блоком `try/except`: збій одного агента фіксується як `failed` і не зупиняє інші агенти.
* Загальний статус запуску: `completed`, `partial` (один з агентів `failed` або `insufficient_data`), `insufficient_data`, `failed`.

## 5. Приклади запуску та тести

```python
from src.agents import MultiAgentPipeline

pipeline = MultiAgentPipeline()
result = pipeline.run(save=True)
print(result.status, result.activation_order, result.total_anomalies_detected)
```

Запуск тестів:
```bash
./.venv/bin/pytest tests/test_stage8_multi_agent.py -v
./.venv/bin/pytest -m "not live" -v
```

## 6. Відомі обмеження

* При малій вибірці в БД (наприклад, 11 компаній) `MLAgent` і `StatisticalAgent` повертають `insufficient_data`, тому `FusionAgent` спирається лише на `BehavioralAgent` та `GraphAgent` (загальний статус запуску `partial`).
* Чисельні `fusion_score` та `risk_level` є дослідницькими індикаторами потенційної аномальності для подальшого експертного перегляду, а не доведенням змови чи порушення.
