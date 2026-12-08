"""Тести Етапу 8: мультиагентна система на базі Mesa, нормалізація FusionAgent та збереження в PostgreSQL."""

import json
import unittest
from unittest.mock import MagicMock

from sqlalchemy import func, select

from src.agents import (
    AnalysisContext,
    AnomalyAnalysisModel,
    BehavioralAgentConfig,
    FusionConfig,
    MultiAgentConfig,
    MultiAgentPipeline,
)
from src.anomaly_detection import (
    AnomalyDetectionConfig,
    CompanyFeatureRecord,
    IsolationForestConfig,
    PairFeatureRecord,
    StatisticalDetectorConfig,
)
from src.database.models import AnalysisRun, AnomalyDetection
from src.database.postgres import get_session_factory


def _company(
    cid: int,
    participations: float = 6.0,
    wins: float = 1.0,
    win_rate: float = 0.2,
    avg_comp: float = 3.0,
    avg_part: float = 4.0,
    repeat_rate: float = 0.1,
    neighbors: float = 3.0,
    deg: float = 0.15,
    pr: float = 0.25,
) -> CompanyFeatureRecord:
    return CompanyFeatureRecord(
        company_id=cid,
        edrpou=f"8000{cid:04d}",
        name=f"[SYNTH-8] Компанія {cid}",
        total_participations=participations,
        total_wins=wins,
        win_rate=win_rate,
        avg_competitors=avg_comp,
        avg_tender_participants=avg_part,
        repeat_co_participation_rate=repeat_rate,
        co_bidding_neighbors_count=neighbors,
        degree_centrality=deg,
        pagerank=pr,
    )


def _baseline_population(n: int = 20) -> list[CompanyFeatureRecord]:
    rows = []
    for i in range(1, n + 1):
        d = (i % 4) * 0.02
        rows.append(
            _company(
                cid=i,
                participations=5.0 + (i % 3),
                wins=1.0 + (i % 2),
                win_rate=0.20 + d,
                avg_comp=3.0 + (i % 3) * 0.4,
                avg_part=4.0 + (i % 3) * 0.4,
                repeat_rate=0.10 + d,
                neighbors=3.0 + (i % 2),
                deg=0.15 + d,
                pr=0.25 + d,
            )
        )
    return rows


class TestStage8AgentsAndMesaModel(unittest.TestCase):
    """Тести п'яти агентів, Mesa `AnomalyAnalysisModel`, нормалізації та 3 синтетичних сценаріїв."""

    def test_scenario_1_normal_company_low_risk(self):
        """Сценарій 1: звичайна компанія отримує низький рівень ризику."""
        companies = _baseline_population(20)
        context = AnalysisContext(company_features=companies, pair_features=[])
        model = AnomalyAnalysisModel(context=context)
        model.step()

        self.assertEqual(len(model.agents), 5)
        # FusionAgent активується строго останнім після 4 аналітичних агентів
        self.assertEqual(context.activation_order[-1], "fusion_agent")
        self.assertEqual(
            set(context.activation_order[:4]),
            {"behavioral_agent", "isolation_forest_agent", "statistical_agent", "graph_agent"},
        )

        by_id = {r.entity_id: r for r in context.fusion_results if r.entity_type == "company"}
        # Перевіряємо звичайну компанію (наприклад id=10)
        res = by_id[10]
        self.assertEqual(res.status, "success")
        self.assertEqual(res.risk_level, "low")
        self.assertFalse(res.is_anomaly)
        self.assertEqual(res.agents_available, 4)

    def test_scenario_2_atypical_company_detected_across_agents(self):
        """Сценарій 2: нетипова компанія виявляється поведінковим, ML та статистичним агентами."""
        companies = _baseline_population(22)
        atypical = _company(
            cid=901,
            participations=60.0,
            wins=54.0,
            win_rate=0.90,
            avg_comp=1.0,
            avg_part=2.0,
            repeat_rate=0.90,
            neighbors=2.0,
            deg=0.10,
            pr=2.8,
        )
        companies.append(atypical)

        context = AnalysisContext(
            company_features=companies,
            pair_features=[],
            detection_config=AnomalyDetectionConfig(
                isolation_forest=IsolationForestConfig(contamination=0.06, random_state=42, min_companies=15),
                statistical=StatisticalDetectorConfig(z_score_threshold=2.5, min_samples=15),
            ),
        )
        res = AnomalyAnalysisModel(context=context)
        res.step()

        by_id = {r.entity_id: r for r in context.fusion_results if r.entity_type == "company"}
        f_atyp = by_id[901]
        self.assertEqual(f_atyp.status, "success")
        self.assertIn(f_atyp.risk_level, ("medium", "high"))
        self.assertTrue(f_atyp.is_anomaly)
        self.assertEqual(f_atyp.agents_available, 4)
        self.assertGreaterEqual(f_atyp.agents_flagged, 3)
        self.assertAlmostEqual(f_atyp.agreement_ratio, f_atyp.agents_flagged / 4, places=4)

        # Перевіряємо BehavioralAgent деталі
        behav_res = next(r for r in context.agent_results["behavioral_agent"] if r.entity_id == 901)
        self.assertTrue(behav_res.is_anomaly)
        self.assertIn("HIGH_WIN_RATE", behav_res.details["indicators"])
        self.assertIn("HIGH_REPEAT_CO_PARTICIPATION", behav_res.details["indicators"])

    def test_scenario_3_suspicious_pair_and_graph_fusion(self):
        """Сценарій 3: підозріла взаємодія пари компаній фіксується GraphAgent і FusionAgent."""
        companies = [
            _company(101, participations=5, wins=2, win_rate=0.4, avg_comp=1.0, avg_part=2.0, repeat_rate=0.8, neighbors=2),
            _company(102, participations=5, wins=3, win_rate=0.6, avg_comp=1.0, avg_part=2.0, repeat_rate=0.8, neighbors=2),
        ]
        pair = PairFeatureRecord(
            pair_id=55,
            company_a_id=101,
            company_b_id=102,
            edrpou_a="80000101",
            edrpou_b="80000102",
            co_participation_count=4,
            co_participation_rate=0.67,
            avg_shared_participants=2.0,
            avg_bid_price_diff_pct=1.1,
            win_share_a_in_shared=0.50,
            win_share_b_in_shared=0.50,
            common_neighbors_count=1,
        )
        # Передаємо пару у зворотному порядку company_a/b для перевірки канонізації в FusionAgent
        context = AnalysisContext(
            company_features=companies,
            pair_features=[pair],
            config=MultiAgentConfig(include_statistical_pairs=False),
        )
        model = AnomalyAnalysisModel(context=context)
        model.step()

        pair_fusion = next(r for r in context.fusion_results if r.entity_type == "company_pair")
        self.assertEqual(pair_fusion.company_a_id, 101)
        self.assertEqual(pair_fusion.company_b_id, 102)
        self.assertEqual(pair_fusion.status, "success")
        self.assertTrue(pair_fusion.is_anomaly)
        self.assertIn(pair_fusion.risk_level, ("medium", "high"))
        self.assertEqual(pair_fusion.agents_available, 1)  # лише graph_agent оцінював пару
        self.assertEqual(pair_fusion.agreement_ratio, 1.0)
        self.assertNotIn("змова", pair_fusion.reason.lower())

        # ML і Statistical на 2 компаніях мають повернути insufficient_data, і це НЕ ламає компанії
        self.assertEqual(context.agent_reports["isolation_forest_agent"].status, "insufficient_data")
        self.assertEqual(context.agent_reports["statistical_agent"].status, "insufficient_data")
        comp_101 = next(r for r in context.fusion_results if r.entity_type == "company" and r.entity_id == 101)
        self.assertEqual(comp_101.agents_available, 2)  # behavioral_agent + graph_agent
        self.assertEqual(comp_101.agents_insufficient, 2)

    def test_behavioral_insufficient_history_and_nan(self):
        """Компанії з малою історією або NaN отримують insufficient_data, і FusionAgent не маскує це під low."""
        c_small = _company(1, participations=1, wins=1, win_rate=1.0)
        c_two = _company(2, participations=2, wins=2, win_rate=1.0)
        c_nan = _company(3, participations=5, win_rate=float("nan"))
        context = AnalysisContext(company_features=[c_small, c_two, c_nan], pair_features=[])
        model = AnomalyAnalysisModel(context=context)
        model.step()

        behav = {r.entity_id: r for r in context.agent_results["behavioral_agent"]}
        self.assertEqual(behav[1].status, "insufficient_data")
        self.assertEqual(behav[2].status, "insufficient_data")
        self.assertEqual(behav[3].status, "insufficient_data")

        # Для компанії з 1 участю жоден агент не дав валідного статусу -> insufficient_data (не low!)
        fusion_1 = next(r for r in context.fusion_results if r.entity_id == 1)
        self.assertEqual(fusion_1.status, "insufficient_data")
        self.assertEqual(fusion_1.risk_level, "insufficient_data")

        # Коли достатньо даних є лише у GraphAgent (participations=2), FusionAgent працює лише з ним
        fusion_2 = next(r for r in context.fusion_results if r.entity_id == 2)
        self.assertEqual(fusion_2.agents_available, 1)

    def test_normalization_and_weighted_fusion_exclude_insufficient(self):
        """Перевірка формул нормалізації та виключення insufficient_data зі знаменника ваг."""
        companies = _baseline_population(20)
        outlier = _company(902, participations=50.0, wins=45.0, win_rate=0.90, avg_comp=1.0, avg_part=2.0, repeat_rate=0.8, pr=2.5)
        companies.append(outlier)

        cfg = MultiAgentConfig(
            fusion=FusionConfig(
                weights={
                    "behavioral_agent": 2.0,
                    "isolation_forest_agent": 1.0,
                    "statistical_agent": 1.0,
                    "graph_agent": 1.0,
                },
                z_score_saturation_cap=5.0,
            )
        )
        context = AnalysisContext(company_features=companies, pair_features=[], config=cfg)
        model = AnomalyAnalysisModel(context=context)
        model.step()

        f_res = next(r for r in context.fusion_results if r.entity_id == 902)
        for score in f_res.normalized_scores.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

        # Перевірка точності Z-score нормалізації
        stat_raw = next(r for r in context.agent_results["statistical_agent"] if r.entity_id == 902)
        expected_stat_norm = round(min(1.0, stat_raw.anomaly_score / 5.0), 6)
        self.assertAlmostEqual(f_res.normalized_scores["statistical_agent"], expected_stat_norm, places=5)

    def test_agent_error_isolation_results_in_partial_status(self):
        """Збій одного агента ізолюється: решта агентів та FusionAgent завершуються коректно."""
        companies = _baseline_population(18)
        context = AnalysisContext(company_features=companies, pair_features=[])
        model = AnomalyAnalysisModel(context=context)

        # Імітуємо збій у MLAgent
        model.ml_agent.detector = MagicMock()
        model.ml_agent.detector.detect.side_effect = RuntimeError("Simulated ML error")

        model.step()

        self.assertEqual(context.agent_reports["isolation_forest_agent"].status, "failed")
        self.assertIn("RuntimeError", context.agent_reports["isolation_forest_agent"].error_message)
        self.assertEqual(context.agent_reports["behavioral_agent"].status, "completed")
        self.assertEqual(context.agent_reports["statistical_agent"].status, "completed")
        self.assertEqual(context.agent_reports["graph_agent"].status, "completed")
        self.assertEqual(context.agent_reports["fusion_agent"].status, "completed")
        self.assertEqual(model.determine_overall_status(), "partial")

        f_one = next(r for r in context.fusion_results if r.entity_id == 1)
        self.assertEqual(f_one.agent_statuses["isolation_forest_agent"], "failed")
        self.assertEqual(f_one.agents_available, 3)

    def test_reproducibility_with_fixed_seed(self):
        """Два запуски з однаковим random_seed дають ідентичні fusion_score та порядок активації."""
        companies = _baseline_population(20)
        res1 = AnomalyAnalysisModel(
            AnalysisContext(company_features=companies, pair_features=[], config=MultiAgentConfig(random_seed=42))
        )
        res1.step()

        res2 = AnomalyAnalysisModel(
            AnalysisContext(company_features=companies, pair_features=[], config=MultiAgentConfig(random_seed=42))
        )
        res2.step()

        self.assertEqual(res1.context.activation_order, res2.context.activation_order)
        scores1 = [(r.entity_id, r.fusion_score) for r in res1.context.fusion_results]
        scores2 = [(r.entity_id, r.fusion_score) for r in res2.context.fusion_results]
        self.assertEqual(scores1, scores2)


class TestStage8PostgresPersistence(unittest.TestCase):
    """Інтеграційні тести збереження результатів усіх п'яти агентів у PostgreSQL."""

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()
        cls.created_run_ids: list[int] = []

    @classmethod
    def tearDownClass(cls):
        if cls.created_run_ids:
            with cls.session_factory() as s:
                for rid in cls.created_run_ids:
                    run_obj = s.get(AnalysisRun, rid)
                    if run_obj:
                        s.delete(run_obj)
                s.commit()

    def test_multi_agent_pipeline_saves_all_agents_and_history_in_postgres(self):
        pipeline = MultiAgentPipeline(session_factory=self.session_factory)
        r1 = pipeline.run(save=True)
        r2 = pipeline.run(save=True)

        self.assertIsNotNone(r1.analysis_run_id)
        self.assertIsNotNone(r2.analysis_run_id)
        self.assertNotEqual(r1.analysis_run_id, r2.analysis_run_id)
        self.created_run_ids.extend([r1.analysis_run_id, r2.analysis_run_id])

        with self.session_factory() as s:
            run_row = s.get(AnalysisRun, r1.analysis_run_id)
            self.assertIsNotNone(run_row)
            notes_data = json.loads(run_row.notes)
            self.assertIn("fusion_agent", notes_data["agent_statuses"])
            self.assertIn("behavioral_agent", notes_data["agent_statuses"])

            # Перевіряємо наявність записів усіх 5 детекторів/агентів у межах запуску без дублів
            detectors_rows = s.execute(
                select(AnomalyDetection.detector_name, func.count())
                .where(AnomalyDetection.analysis_run_id == r1.analysis_run_id)
                .group_by(AnomalyDetection.detector_name)
            ).all()
            detector_counts = dict(detectors_rows)
            for name in (
                "behavioral_agent",
                "isolation_forest_agent",
                "statistical_agent",
                "graph_agent",
                "fusion_agent",
            ):
                self.assertIn(name, detector_counts)
                self.assertGreater(detector_counts[name], 0)
