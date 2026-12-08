# Етап 7. Модуль виявлення аномалій (`src/anomaly_detection/`)

## 1. Призначення та архітектура

Модуль `src/anomaly_detection/` використовує числові ознаки Етапу 6 із таблиць PostgreSQL (`company_features` і `company_pair_features`) та реалізує три незалежні аналітичні методи:

1. **`IsolationForestDetector`** (`isolation_forest.py`) — метод машинного навчання без учителя (`scikit-learn`) для виявлення компаній з нетиповою комбінацією поведінкових і графових характеристик.
2. **`StatisticalAnomalyDetector`** (`statistical_detector.py`) — статистичне виявлення викидів за стандартизованою оцінкою $Z = \frac{x - \mu}{\sigma}$.
3. **`GraphAnomalyDetector`** (`graph_detector.py`) — набір прозорих індикаторів потенційно підозрілих моделей взаємодії компаній та пар компаній у мережі торгів.

Усі методи повертають єдину типізовану структуру `AnomalyDetectionResult` (Pydantic), а результати запусків зберігаються в таблицях PostgreSQL `analysis_runs` та `anomaly_detections`.

---

## 2. Використані ознаки та формування оцінок

### Isolation Forest
* **Ознаки (`CompanyFeatures`)**: `total_participations`, `total_wins`, `win_rate`, `avg_competitors`, `avg_tender_participants`, `repeat_co_participation_rate`, `co_bidding_neighbors_count`, `degree_centrality`, `pagerank`. Ідентифікатори (`company_id`, `edrpou`) до матриці ознак не потрапляють.
* **Обробка пропусків та констант**: рядки з `NaN`/`Inf` виключаються з навчання та отримують статус `insufficient_data` без штучного заповнення; константні ознаки ($\sigma \approx 0$) відкидаються.
* **Score та прапорець**: `anomaly_score = -score_samples(X)` (завжди позитивний; більше значення означає сильніше відхилення). `is_anomaly = (predict == -1)`.
* **Обмеження**: потребує мінімальної вибірки (`min_companies = 15` за замовчуванням); на менших вибірках повертає статус `insufficient_data`.

### Statistical Detector (Z-score)
* **Ознаки**: `total_participations`, `win_rate`, `avg_competitors`, `avg_tender_participants`, `repeat_co_participation_rate`, `co_bidding_neighbors_count`, `degree_centrality`, `pagerank` (окремо для компаній; для пар передбачений незалежний метод `detect_pairs()` без змішування сукупностей).
* **Score та прапорець**: `anomaly_score = max(|Z|)` по всіх активних ознаках ($\sigma > 0$, кількість скінченних спостережень `>= min_samples`). `is_anomaly = True`, якщо кількість ознак із `|Z| >= z_score_threshold` (`2.5`) досягає `min_deviation_features`.
* **Обмеження**: чутливість $Z$-score до асиметричних розподілів і викидів у малих вибірках.

### Graph-based Anomaly Detector
* **Ознаки**: для компаній (`repeat_co_participation_rate`, `total_participations`, `co_bidding_neighbors_count`, `degree_centrality`, `pagerank`) та для пар (`co_participation_count`, `co_participation_rate`, `avg_shared_participants`, `avg_bid_price_diff_pct`, `win_share_a_in_shared`, `win_share_b_in_shared`, `common_neighbors_count`).
* **Правила**: оцінюють повторювану спільну участь з урахуванням відносної частки (`co_participation_rate`), близькі ціни (`avg_bid_price_diff_pct <= 3.0%`), чергування перемог, спільних сусідів у мережі та концентровану повторювану співпрацю. Висока центральність без повторюваних патернів не позначається як аномалія.
* **Score та прапорець**: зважена сума спрацьованих індикаторів у діапазоні `[0.0, 1.0]`; `is_anomaly = (score >= 0.4)`. Результати описуються як *індикатори потенційно підозрілої взаємодії*, а не як доведена змова.

---

## 3. Приклади запуску

```python
from src.anomaly_detection import AnomalyDetectionPipeline

pipeline = AnomalyDetectionPipeline()

# Незалежний запуск окремих методів (для використання агентами на Етапі 8)
if_summary = pipeline.run_isolation_forest()
stat_summary = pipeline.run_statistical()
graph_summary = pipeline.run_graph()

# Повний запуск із збереженням у PostgreSQL (analysis_runs + anomaly_detections)
run_result = pipeline.run(save=True)
```

## 4. Запуск тестів

```bash
./.venv/bin/pytest tests/test_stage7_anomaly_detection.py -v
./.venv/bin/pytest -m "not live" -v
```
