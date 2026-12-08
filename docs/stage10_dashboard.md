# Етап 10. Локальний графічний інтерфейс на базі Plotly Dash (`src/dashboard/`)

## 1. Архітектура вебдашборду

Графічний інтерфейс реалізовано без окремого FastAPI/REST-прошарку — додаток **Plotly Dash 4.5.2** працює напряму поверх наявних модулів Python, PostgreSQL, Neo4j і Redis із чітким розмежуванням рівнів:

* [`data_service.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/data_service.py) — сервісний шар (`DashboardDataService`), ізольований від UI-компонентів;
* [`synthetic_benchmark.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/synthetic_benchmark.py) — ізольований генератор `[SYNTHETIC BENCHMARK]` (`train`/`val`/`test`) без збереження у робочі таблиці БД;
* [`figures.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/figures.py) — чиста побудова графіків Plotly;
* [`layout.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/layout.py) і [`callbacks.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/callbacks.py) — структура 5 вкладок і callback-обробники;
* [`app.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/dashboard/app.py) — точка входу локального сервера (`127.0.0.1:8050`).

```mermaid
flowchart TB
    User["Експерт / Дослідник у браузері (127.0.0.1:8050)"] --> DashApp["Plotly Dash UI (layout.py + callbacks.py)"]
    DashApp --> T1["Вкладка 1: Стан БД, дозавантаження Prozorro та ExperimentRunner"]
    DashApp --> T2["Вкладка 2: Таблиця аномалій та Explainability"]
    DashApp --> T3["Вкладка 3: Консенсус, trust_score та експертний фідбек"]
    DashApp --> T4["Вкладка 4: Граф взаємодії учасників (Cytoscape)"]
    DashApp --> T5["Вкладка 5: Порівняння 6 підходів (ExperimentComparator)"]

    T1 & T2 & T3 & T4 & T5 --> Service["DashboardDataService (data_service.py)"]
    Service --> Runners["ExperimentRunner / ExperimentComparator / MultiAgentPipeline"]
    Service --> Reg["AgentReputationRegistry (update_from_feedback)"]
    Service --> PG["PostgreSQL (AnalysisRun, AnomalyDetection, AgentReputationHistory, ConsensusEvent)"]
    Service --> Neo["Neo4j (PARTICIPATED_IN, LOCATED_AT, DIRECTS)"]
    Service --> Coll["ProzorroCollector / FeaturePipeline"]
```

---

## 2. Функціональність вкладок

1. **Стан системи та запуск аналізу (`tab-overview`)**:
   * Індикатори здоров'я PostgreSQL, Neo4j і Redis (`check_data_services_health()`), статистика датасету (`tenders`, `lots`, `companies`, `company_features`, `company_pair_features`, `analysis_runs`) та чесні попередження за малої вибірки (`< 15` компаній).
   * Безпечне дозавантаження даних Prozorro (`ProzorroCollector`) та перерахунок ознак (`FeaturePipeline`).
   * Запуск `ExperimentRunner` у всіх 3 режимах (`individual`, `static_ensemble`, `adaptive_mesa`) на реальній БД або `[SYNTHETIC BENCHMARK]`, а також завантаження будь-якого збереженого `AnalysisRun`.
2. **Аномалії та пояснюваність (`tab-anomalies`)**:
   * Фільтрація за `risk_level` (`high`, `medium`, `low`, `insufficient_data`), статусом та мінімальним порогом `score`.
   * Детальна картка обраної сутності: по-агентні оцінки (`behavioral_agent`, `isolation_forest_agent`, `statistical_agent`, `graph_agent`, `fusion_agent`), `normalized_scores`, `applied_trust_scores`, `effective_weights`, `agreement_ratio`, топ відхилених ознак та порівняння первинних оцінок із результатами `reverify()`.
3. **Консенсус, репутація та експертний фідбек (`tab-reputation`)**:
   * Порівняльні графіки `trust_score` і адаптивних ваг, історія змін `AgentReputationHistory`, таблиця `type_trust_scores`, таблиця `ConsensusEvent`.
   * Форма подання експертної оцінки (`Підтвердити аномалію` / `Помилкове спрацювання — норма` + тип аномалії), що викликає `AgentReputationRegistry.update_from_feedback(...)`.
4. **Граф взаємодії учасників (`tab-graph`)**:
   * Інтерактивний граф `dash-cytoscape` на даних Neo4j (з автоматичним fallback на PostgreSQL при недоступності Neo4j) або `[SYNTHETIC BENCHMARK]`: спільна участь, перемоги, спільні адреси та спільні керівники, підсвічування ризику та фільтрація околиці вибраної сутності.
5. **Порівняння підходів (`tab-comparison`)**:
   * Порівняння всіх 6 підходів (`ExperimentComparator`) на реальній БД (чесно без фіктивних метрик за відсутності `ground_truth`, із виведенням `ComparisonReport.limitations`) або на ізольованих `train`/`val`/`test` вибірках `[SYNTHETIC BENCHMARK]`.

---

## 3. Команди запуску та тестування

Локальний запуск вебдашборду:

```bash
./.venv/bin/python -m src.dashboard.app
```

Або через головну точку входу проєкту:

```bash
./.venv/bin/python main.py --dashboard --host 127.0.0.1 --port 8050
```

Після запуску інтерфейс доступний за адресою: `http://127.0.0.1:8050`

Запуск тестів дашборду та всього offline-набору проєкту:

```bash
./.venv/bin/pytest tests/test_stage10_dashboard.py -v
./.venv/bin/pytest -m "not live" -v
```
