# Експериментальне порівняння підходів виявлення аномалій (`src/experiments/`)

## 1. Мета експериментального модуля

Модуль `src/experiments/` реалізує єдиний інтерфейс запуску (`ExperimentRunner`) та методику коректного порівняння (`ExperimentComparator`) трьох парадигм виявлення аномалій у закупівлях Prozorro на спільній сукупності ознак (`CompanyFeatureRecord`, `PairFeatureRecord`):

1. **Режим 1: Individual Detectors** (одиночні детектори без ансамблю та без Mesa):
   * `isolation_forest` (`IsolationForestDetector`)
   * `graph_detector` (`GraphAnomalyDetector`)
   * `one_class_svm` (`OneClassSVMDetector`, RBF-ядро, нелінійний метод опорних векторів для одного класу)
2. **Режим 2: Static Ensemble** (класичний статичний ансамбль поверх тих самих 3 детекторів, без Mesa, без `trust_score`, без повторної перевірки):
   * `averaging` — середнє арифметичне нормованих у `[0.0, 1.0]` оцінок;
   * `voting` — мажоритарне голосування (`min_votes`, за замовчуванням `2`).
3. **Режим 3: Adaptive Multi-Agent System on Mesa** (`adaptive_mesa`):
   * мультиагентна модель `AnomalyAnalysisModel` (Mesa 3.5.4) з адаптивними вагами `trust_score` та консенсусним циклом повторних перевірок `reverify(...)`.

---

## 2. Архітектури трьох режимів (Mermaid)

### 2.1. Режим 1: Individual Detectors (ізольований детектор)

```mermaid
flowchart LR
    Data["PostgreSQL / Feature Records"] --> Dispatch{"ExperimentRunner (mode = individual)"}
    Dispatch -- "isolation_forest" --> IF["IsolationForestDetector (raw score min-max)"]
    Dispatch -- "graph_detector" --> GD["GraphAnomalyDetector (rule score in 0..1)"]
    Dispatch -- "one_class_svm" --> SVM["OneClassSVMDetector (RBF + sigmoid in 0..1)"]
    IF --> Pred["Unified EntityPrediction"]
    GD --> Pred
    SVM --> Pred
    Pred --> DB["PostgreSQL: analysis_runs (execution_mode = individual)"]
```

### 2.2. Режим 2: Static Ensemble (Averaging та Voting без Mesa)

```mermaid
flowchart LR
    Data["Feature Records (Company + Pair)"] --> Ens["StaticEnsembleRunner (без Mesa і trust_score)"]
    subgraph Detectors ["Незалежні детектори Режиму 1"]
        D1["IsolationForestDetector"]
        D2["GraphAnomalyDetector"]
        D3["OneClassSVMDetector"]
    end
    Ens --> D1
    Ens --> D2
    Ens --> D3
    D1 --> Norm["Єдина нормалізація у [0.0, 1.0] + ігнор insufficient_data/failed"]
    D2 --> Norm
    D3 --> Norm
    Norm -- "method = averaging" --> Avg["Усереднення по валідних детекторах"]
    Norm -- "method = voting" --> Vote["Голосування >= min(min_votes, valid_cnt)"]
    Avg --> Out["EntityPrediction + DB (execution_mode = static_ensemble)"]
    Vote --> Out
```

### 2.3. Режим 3: Adaptive Multi-Agent System на базі Mesa 3.5.4

```mermaid
flowchart TB
    Val["Окрема validation вибірка + feedback"] --> Reg["AgentReputationRegistry (калібрування trust_score і ваг)"]
    Test["Test вибірка (без витоку тестових міток)"] --> Ctx["AnalysisContext"]
    Reg --> Ctx
    subgraph MesaCycle ["AnomalyAnalysisModel (Mesa AgentSet)"]
        P1["BehavioralAgent, MLAgent, StatisticalAgent, GraphAgent"] --> P2["FusionAgent (зважене об'єднання з trust_score)"]
        P2 --> Gate{"Розбіжність між агентами?"}
        Gate -- Так, round < max --> Re["Цільова reverify(...) (без перезапису вихідних оцінок)"]
        Re --> P2Final["Фінальне рішення FusionAgent + ConsensusEvent"]
        Gate -- Ні або ліміт --> P2Final
    end
    Ctx <--> MesaCycle
    P2Final --> Store["PostgreSQL: analysis_runs, anomaly_detections, agent_reputation_history, consensus_events"]
```

---

## 3. Додатковий незалежний ML-детектор (`OneClassSVMDetector`)

Файл: [`one_class_svm.py`](file:///Users/valentynzatserkovnyi/PycharmProjects/Multi-Agent%20Anomaly%20Analysis%20System/src/anomaly_detection/one_class_svm.py)

* **Відмінність від наявних детекторів**: `IsolationForest` будує ансамбль ізоляційних дерев, `StatisticalAnomalyDetector` оцінює одномірні Z-score відхилення по окремих ознаках, а `OneClassSVMDetector` будує нелінійну відокремлювальну гіперповерхню в просторі ознак через RBF-ядро (`kernel="rbf"`, `nu=0.1`, `gamma="scale"`).
* **Ознаки**: використовуються ті самі 9 числових ознак `CompanyFeatures` без витоку ідентифікаторів (`company_id`, `edrpou` виключаються з матриці ознак).
* **Очистка та крайні випадки**: записи з `NaN`/`Inf` виключаються як `insufficient_data` без штучної імпутації нулями; константні стовпці відкидаються; при `< min_companies` (за замовчуванням 15) повертається чесний статус `insufficient_data`.
* **Нормалізація оцінки**: вихід `-decision_function(X)` перетворюється функцією $\sigma(z) = \frac{1}{1 + e^{-z}}$ у суворо обмежений інтервал $(0.0, 1.0)$.

---

## 4. Правила чесного порівняння та уникнення витоку даних

1. **Єдина нормалізація в `[0.0, 1.0]`**:
   * `OneClassSVM` та `GraphDetector` вже повертають `[0.0, 1.0]`.
   * `IsolationForest` приводиться до `[0.0, 1.0]` порогово-центрованою сигмоїдою `1 / (1 + exp(8 * decision_function))` (межа рішення `0.0` $\mapsto 0.50$, із fallback на `min-max`).
   * За наявності окремої `train_companies` вибірки `StandardScaler`, `IsolationForest` і `OneClassSVM` навчаються виключно на `train`, без витоку тестових розподілів.
   * Сутності зі статусами `insufficient_data` або `error` виключаються зі знаменників у `StaticEnsembleRunner` та не вважаються «негативними голосами» при голосуванні.
2. **Калібрування без витоку (`calibrate_reputation_on_validation`)**:
   * У `ExperimentComparator.compare(...)` калібрування `trust_score` та адаптивних ваг відбувається **виключно** на окремій вибірці `val_companies` / `val_feedback`.
   * Тестова розмітка `test_ground_truth` передається **тільки** у фінальний розрахунок метрик і ніколи не потрапляє в `AgentReputationRegistry` чи конфігурацію детекторів.
3. **Заборона фіктивних метрик без ground truth**:
   * Якщо `test_ground_truth` не передано (`None` або порожній словник), `ApproachComparisonMetrics.metrics_available` встановлюється в `False`, а `precision`, `recall`, `f1_score`, `pr_auc`, `false_positives`, `false_negatives` повертаються як `None` разом із явними нотатками у `ComparisonReport.limitations`.

---

## 5. Спостережені результати перевірки

### 5.1. Перевірка на реальному датасеті БД (`11 companies`, `2 pairs`, без `ground_truth`)

Під час запуску `ExperimentComparator` без зовнішніх міток зафіксовано `has_ground_truth = False`, усі 6 класифікаційних метрик — `null`, зафіксовано обмеження:
* відсутня достовірна розмітка (наведено лише технічні показники: кількість оброблених сутностей і час виконання);
* без валідаційного feedback ваги Mesa залишаються рівними початковим;
* на малій вибірці `11 < 15` ML-детектори та Z-score повертають `insufficient_data`.

### 5.2. Перевірка на синтетичній валідаційно-тестовій вибірці (`35` тестових сутностей: `33` компанії + `2` пари, з валідацією на окремому спліті)

| Підхід | Режим | Precision | Recall | F1-score | PR-AUC | FP | FN | Reverification |
|---|---|---|---|---|---|---|---|---|
| 1. Isolation Forest | `individual` | 0.7500 | 1.0000 | 0.8571 | 1.0000 | 1 | 0 | 0 |
| 2. Graph Analysis | `individual` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 3. One-Class SVM | `individual` | 0.1667 | 0.3333 | 0.2222 | 0.1991 | 5 | 2 | 0 |
| 4. Static Ensemble (Averaging) | `static_ensemble` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 5. Static Ensemble (Voting) | `static_ensemble` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 6. Adaptive Multi-Agent (Mesa) | `adaptive_mesa` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 2 |

> [!NOTE]
> Результати вище отримані на контрольованому синтетичному сценарії (30 нормальних компаній + 3 аномальні/прикордонні компанії + 2 пари компаній) для верифікації обчислення всіх метрик та механізму консенсусу (`reverification_count = 2`). Для повноцінного емпіричного дослідження на реальних даних Prozorro необхідне розширення вибірки та підготовка незалежної експертної розмітки.

---

## 6. Програмний інтерфейс запуску

```python
from src.experiments import ExperimentComparator, ExperimentRunner

runner = ExperimentRunner()
run_ind = runner.run(mode="individual", detector="one_class_svm", save=False)
run_ens = runner.run(mode="static_ensemble", ensemble_method="voting", min_votes=2, save=False)
run_mesa = runner.run(mode="adaptive_mesa", save=True)
```
