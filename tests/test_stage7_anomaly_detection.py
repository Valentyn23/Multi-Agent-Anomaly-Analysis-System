"""Тести Етапу 7: Isolation Forest, Statistical Z-score, Graph Detector та AnomalyDetectionPipeline."""

import math
from datetime import datetime, timezone
import unittest
from uuid import uuid4

from sqlalchemy import func, select

from src.anomaly_detection import (
    AnomalyDetectionConfig,
    AnomalyDetectionPipeline,
    CompanyFeatureRecord,
    GraphAnomalyDetector,
    GraphDetectorConfig,
    IsolationForestConfig,
    IsolationForestDetector,
    PairFeatureRecord,
    StatisticalAnomalyDetector,
    StatisticalDetectorConfig,
)
from src.database.models import AnalysisRun, AnomalyDetection, Company, CompanyFeatures, CompanyPairFeatures
from src.database.postgres import get_session_factory


def _make_company_record(
    company_id: int,
    total_participations: float = 5.0,
    total_wins: float = 1.0,
    win_rate: float = 0.2,
    avg_competitors: float = 3.0,
    avg_tender_participants: float = 4.0,
    repeat_rate: float = 0.1,
    neighbors: float = 3.0,
    degree_centrality: float = 0.15,
    pagerank: float = 0.25,
) -> CompanyFeatureRecord:
    return CompanyFeatureRecord(
        company_id=company_id,
        edrpou=f"7000{company_id:04d}",
        name=f"[SYNTH-7] Компанія {company_id}",
        total_participations=total_participations,
        total_wins=total_wins,
        win_rate=win_rate,
        avg_competitors=avg_competitors,
        avg_tender_participants=avg_tender_participants,
        repeat_co_participation_rate=repeat_rate,
        co_bidding_neighbors_count=neighbors,
        degree_centrality=degree_centrality,
        pagerank=pagerank,
    )


def _normal_company_population(count: int = 20) -> list[CompanyFeatureRecord]:
    """Генерує помірну синтетичну вибірку компаній без екстремальних викидів."""
    records = []
    for i in range(1, count + 1):
        delta = (i % 5) * 0.02
        records.append(
            _make_company_record(
                company_id=i,
                total_participations=4.0 + (i % 4),
                total_wins=1.0 + (i % 2),
                win_rate=0.20 + delta,
                avg_competitors=2.5 + (i % 3) * 0.5,
                avg_tender_participants=3.5 + (i % 3) * 0.5,
                repeat_rate=0.10 + delta,
                neighbors=2.0 + (i % 3),
                degree_centrality=0.10 + (i % 3) * 0.05,
                pagerank=0.20 + delta,
            )
        )
    return records


class TestIsolationForestDetector(unittest.TestCase):
    """Unit-тести для IsolationForestDetector."""

    def test_detects_synthetic_outlier_and_positive_score_ordering(self):
        records = _normal_company_population(25)
        # Аномальна компанія: надзвичайно багато участей, 98% перемог, високий PageRank
        outlier = _make_company_record(
            company_id=999,
            total_participations=150.0,
            total_wins=147.0,
            win_rate=0.98,
            avg_competitors=0.5,
            avg_tender_participants=1.5,
            repeat_rate=0.95,
            neighbors=1.0,
            degree_centrality=0.05,
            pagerank=3.5,
        )
        records.append(outlier)

        detector = IsolationForestDetector(
            IsolationForestConfig(n_estimators=100, contamination=0.08, random_state=42, min_companies=15)
        )
        summary = detector.detect(records)

        self.assertEqual(summary.status, "success")
        self.assertEqual(summary.valid_entities, 26)
        by_id = {r.entity_id: r for r in summary.results}
        res_outlier = by_id[999]
        self.assertTrue(res_outlier.is_anomaly)
        self.assertEqual(res_outlier.status, "success")
        self.assertGreater(res_outlier.anomaly_score, 0.0)
        # Позитивний score викиду вищий за типових представників
        normal_scores = [r.anomaly_score for cid, r in by_id.items() if cid != 999]
        self.assertGreater(res_outlier.anomaly_score, sum(normal_scores) / len(normal_scores))
        # Напрямок: чим нижчий decision_function, тим вищий anomaly_score
        self.assertLess(res_outlier.details["decision_function"], 0.0)
        self.assertNotIn("шахрайств", res_outlier.reason.lower())

    def test_insufficient_companies_returns_insufficient_data(self):
        records = _normal_company_population(10)
        detector = IsolationForestDetector(IsolationForestConfig(min_companies=15))
        summary = detector.detect(records)

        self.assertEqual(summary.status, "insufficient_data")
        self.assertEqual(summary.anomalies_count, 0)
        self.assertTrue(all(r.status == "insufficient_data" and not r.is_anomaly for r in summary.results))

    def test_handles_nan_and_inf_without_artificial_imputation(self):
        records = _normal_company_population(18)
        nan_rec = _make_company_record(company_id=501, win_rate=float("nan"))
        inf_rec = _make_company_record(company_id=502, pagerank=float("inf"))
        records.extend([nan_rec, inf_rec])

        detector = IsolationForestDetector(IsolationForestConfig(min_companies=15, random_state=42))
        summary = detector.detect(records)

        self.assertEqual(summary.status, "success")
        self.assertEqual(summary.valid_entities, 18)
        by_id = {r.entity_id: r for r in summary.results}
        self.assertEqual(by_id[501].status, "insufficient_data")
        self.assertFalse(by_id[501].is_anomaly)
        self.assertEqual(by_id[502].status, "insufficient_data")
        self.assertFalse(by_id[502].is_anomaly)

    def test_constant_features_are_dropped_cleanly(self):
        # Якщо всі ознаки константні — модель не падає, повертає insufficient_data
        const_records = [_make_company_record(company_id=i) for i in range(1, 20)]
        detector = IsolationForestDetector(IsolationForestConfig(min_companies=15))
        summary = detector.detect(const_records)
        self.assertEqual(summary.status, "insufficient_data")

    def test_no_company_id_leakage_and_reproducibility(self):
        records_a = _normal_company_population(20)
        records_b = _normal_company_population(20)
        # Змінюємо лише company_id першої компанії на гігантське число
        records_b[0].company_id = 9999999

        detector = IsolationForestDetector(IsolationForestConfig(min_companies=15, random_state=42))
        sum_a = detector.detect(records_a)
        sum_b = detector.detect(records_b)

        self.assertNotIn("company_id", sum_a.results[0].details["used_features"])
        # Оцінка та результат мають бути ідентичними незалежно від ID
        self.assertEqual(sum_a.results[0].anomaly_score, sum_b.results[0].anomaly_score)
        self.assertEqual(sum_a.results[0].is_anomaly, sum_b.results[0].is_anomaly)


class TestStatisticalAnomalyDetector(unittest.TestCase):
    """Unit-тести для StatisticalAnomalyDetector (Z-score)."""

    def test_detects_extreme_zscore_deviation_accurately(self):
        records = _normal_company_population(20)
        # Компанія з різко вищим win_rate і кількістю участей
        extreme = _make_company_record(company_id=888, total_participations=80.0, total_wins=78.0, win_rate=0.975)
        records.append(extreme)

        detector = StatisticalAnomalyDetector(StatisticalDetectorConfig(z_score_threshold=2.5, min_samples=15))
        summary = detector.detect_companies(records)

        self.assertEqual(summary.status, "success")
        by_id = {r.entity_id: r for r in summary.results}
        res = by_id[888]
        self.assertTrue(res.is_anomaly)
        self.assertGreaterEqual(res.details["deviation_count"], 2)
        self.assertIn("total_participations", res.details["exceeded_features"])

        # Перевірка точності формули Z = (x - mean) / std
        vals = [r.total_participations for r in records]
        mean_p = sum(vals) / len(vals)
        std_p = math.sqrt(sum((v - mean_p) ** 2 for v in vals) / len(vals))
        expected_z = (80.0 - mean_p) / std_p
        self.assertAlmostEqual(res.details["z_scores"]["total_participations"], expected_z, places=3)

    def test_no_anomalies_in_uniform_normal_sample(self):
        records = _normal_company_population(20)
        detector = StatisticalAnomalyDetector(StatisticalDetectorConfig(z_score_threshold=2.5, min_samples=15))
        summary = detector.detect_companies(records)

        self.assertEqual(summary.status, "success")
        self.assertEqual(summary.anomalies_count, 0)

    def test_zero_std_feature_skipped_and_missing_values_handled(self):
        records = _normal_company_population(18)
        # Робимо win_rate ідентичним (std == 0) для всіх
        for r in records:
            r.win_rate = 0.25
        records[0].pagerank = float("nan")

        detector = StatisticalAnomalyDetector(StatisticalDetectorConfig(min_samples=15))
        summary = detector.detect_companies(records)
        self.assertEqual(summary.status, "success")
        first = summary.results[0]
        self.assertIn("win_rate", first.details["skipped_zero_std_features"])
        self.assertIn("pagerank", first.details["skipped_missing_features"])

    def test_insufficient_samples_returns_insufficient_data(self):
        records = _normal_company_population(8)
        detector = StatisticalAnomalyDetector(StatisticalDetectorConfig(min_samples=15))
        summary = detector.detect_companies(records)
        self.assertEqual(summary.status, "insufficient_data")


class TestGraphAnomalyDetector(unittest.TestCase):
    """Unit-тести для GraphAnomalyDetector (правила без хибних спрацювань на центральність)."""

    def test_detects_suspicious_pair_co_bidding_close_prices_and_rotation(self):
        c1 = _make_company_record(1, total_participations=4, repeat_rate=0.75, neighbors=2, degree_centrality=0.2)
        c2 = _make_company_record(2, total_participations=4, repeat_rate=0.75, neighbors=2, degree_centrality=0.2)
        pair = PairFeatureRecord(
            pair_id=10,
            company_a_id=1,
            company_b_id=2,
            edrpou_a="70000001",
            edrpou_b="70000002",
            co_participation_count=3,
            co_participation_rate=0.60,
            avg_shared_participants=2.0,
            avg_bid_price_diff_pct=1.2,
            win_share_a_in_shared=0.33,
            win_share_b_in_shared=0.67,
            common_neighbors_count=1,
        )

        detector = GraphAnomalyDetector(GraphDetectorConfig())
        summary = detector.detect([c1, c2], [pair])

        pair_res = next(r for r in summary.results if r.entity_type == "company_pair")
        self.assertTrue(pair_res.is_anomaly)
        self.assertIn("FREQUENT_CO_PARTICIPATION", pair_res.details["triggered_rules"])
        self.assertIn("CLOSE_BID_PRICES", pair_res.details["triggered_rules"])
        self.assertIn("REPEATED_WIN_ROTATION", pair_res.details["triggered_rules"])
        self.assertIn("COMMON_NEIGHBORS_CLUSTER", pair_res.details["triggered_rules"])
        self.assertIn("потенційно підозрілий патерн", pair_res.reason.lower())
        self.assertNotIn("картель", pair_res.reason.lower())

    def test_high_centrality_alone_does_not_trigger_anomaly(self):
        # Активний учасник ринку з високим degree_centrality і PageRank, але низькою повторюваністю
        hub_company = _make_company_record(
            1,
            total_participations=50,
            repeat_rate=0.08,
            neighbors=45,
            degree_centrality=0.90,
            pagerank=2.8,
        )
        detector = GraphAnomalyDetector(GraphDetectorConfig())
        summary = detector.detect([hub_company], [])
        res = summary.results[0]
        self.assertEqual(res.status, "success")
        self.assertFalse(res.is_anomaly)
        self.assertEqual(res.details["triggered_rules"], [])

    def test_context_aware_pair_count_for_large_history(self):
        # 2 спільні участі серед 200 торгів (Jaccard=0.01) не мають давати FREQUENT_CO_PARTICIPATION
        c1 = _make_company_record(1, total_participations=120, repeat_rate=0.05)
        c2 = _make_company_record(2, total_participations=100, repeat_rate=0.05)
        pair = PairFeatureRecord(
            pair_id=11,
            company_a_id=1,
            company_b_id=2,
            edrpou_a="70000001",
            edrpou_b="70000002",
            co_participation_count=2,
            co_participation_rate=0.009,
            avg_shared_participants=6.0,
            avg_bid_price_diff_pct=15.0,
            win_share_a_in_shared=0.5,
            win_share_b_in_shared=0.0,
            common_neighbors_count=0,
        )
        detector = GraphAnomalyDetector(GraphDetectorConfig())
        summary = detector.detect([c1, c2], [pair])
        pair_res = next(r for r in summary.results if r.entity_type == "company_pair")
        self.assertFalse(pair_res.is_anomaly)
        self.assertNotIn("FREQUENT_CO_PARTICIPATION", pair_res.details["triggered_rules"])

    def test_insufficient_data_for_minimal_company_and_pair(self):
        c1 = _make_company_record(1, total_participations=1, repeat_rate=0.0)
        pair = PairFeatureRecord(
            pair_id=12,
            company_a_id=1,
            company_b_id=2,
            edrpou_a="70000001",
            edrpou_b="70000002",
            co_participation_count=1,
            co_participation_rate=1.0,
            avg_shared_participants=2.0,
            avg_bid_price_diff_pct=1.0,
            win_share_a_in_shared=1.0,
            win_share_b_in_shared=0.0,
            common_neighbors_count=0,
        )
        detector = GraphAnomalyDetector(GraphDetectorConfig())
        summary = detector.detect([c1], [pair])
        self.assertEqual(summary.results[0].status, "insufficient_data")
        self.assertEqual(summary.results[1].status, "insufficient_data")


class TestDetectionPipelinePostgres(unittest.TestCase):
    """Інтеграційні тести AnomalyDetectionPipeline та збереження у PostgreSQL."""

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()
        cls.created_run_ids: list[int] = []

    @classmethod
    def tearDownClass(cls):
        # Прибираємо тестові запуски аналізу з PostgreSQL
        if cls.created_run_ids:
            with cls.session_factory() as s:
                for rid in cls.created_run_ids:
                    run_obj = s.get(AnalysisRun, rid)
                    if run_obj:
                        s.delete(run_obj)
                s.commit()

    def test_independent_and_full_pipeline_persistence_in_postgres(self):
        pipeline = AnomalyDetectionPipeline(session_factory=self.session_factory)

        # 1. Незалежні запуски без збереження
        if_sum = pipeline.run_isolation_forest(save=False)
        stat_sum = pipeline.run_statistical(save=False)
        graph_sum = pipeline.run_graph(save=False)
        self.assertEqual(if_sum.detector_name, "isolation_forest")
        self.assertEqual(stat_sum.detector_name, "statistical_zscore")
        self.assertEqual(graph_sum.detector_name, "graph_detector")
        # Статус ML/Z-score має суворо відповідати порогу мінімальної вибірки (15 компаній)
        expected_ml_status = "insufficient_data" if if_sum.valid_entities < 15 else "success"
        self.assertEqual(if_sum.status, expected_ml_status)
        self.assertEqual(stat_sum.status, expected_ml_status)

        # 2. Два послідовні запуски pipeline зі збереженням не перезаписують один одного
        run1 = pipeline.run(save=True)
        run2 = pipeline.run(save=True)
        self.assertIsNotNone(run1.analysis_run_id)
        self.assertIsNotNone(run2.analysis_run_id)
        self.assertNotEqual(run1.analysis_run_id, run2.analysis_run_id)
        self.created_run_ids.extend([run1.analysis_run_id, run2.analysis_run_id])

        with self.session_factory() as s:
            cnt1 = s.execute(
                select(func.count()).select_from(AnomalyDetection).where(
                    AnomalyDetection.analysis_run_id == run1.analysis_run_id
                )
            ).scalar()
            cnt2 = s.execute(
                select(func.count()).select_from(AnomalyDetection).where(
                    AnomalyDetection.analysis_run_id == run2.analysis_run_id
                )
            ).scalar()
            self.assertEqual(cnt1, run1.total_entities_analyzed)
            self.assertEqual(cnt2, run2.total_entities_analyzed)

    def test_empty_population_pipeline_handled_gracefully(self):
        # Перевірка стійкості на порожніх списках
        if_res = IsolationForestDetector().detect([])
        stat_res = StatisticalAnomalyDetector().detect_companies([])
        graph_res = GraphAnomalyDetector().detect([], [])
        self.assertEqual(if_res.status, "insufficient_data")
        self.assertEqual(stat_res.status, "insufficient_data")
        self.assertEqual(graph_res.status, "insufficient_data")
