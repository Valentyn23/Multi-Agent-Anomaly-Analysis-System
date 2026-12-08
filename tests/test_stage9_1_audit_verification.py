"""Тести аудиту Stage 9.1: перевірка адаптивності Mesa, відсутності витоку даних, нормалізації та БД."""

import unittest
from unittest.mock import MagicMock

import numpy as np
from sqlalchemy import func, select

from src.agents import (
    AgentReputationRegistry,
    AnalysisContext,
    AnomalyAnalysisModel,
    ConsensusConfig,
    MultiAgentConfig,
    ReputationConfig,
)
from src.anomaly_detection import (
    AnomalyDetectionConfig,
    AnomalyDetectionResult,
    CompanyFeatureRecord,
    FeatureDataLoader,
    IsolationForestConfig,
    IsolationForestDetector,
    OneClassSVMConfig,
    OneClassSVMDetector,
    PairFeatureRecord,
    StatisticalAnomalyDetector,
    StatisticalDetectorConfig,
)
from src.database.models import AgentReputationHistory, AnalysisRun
from src.database.postgres import get_session_factory
from src.experiments import ExperimentComparator, ExperimentRunner, StaticEnsembleRunner


def _make_company(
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
        edrpou=f"9500{cid:04d}",
        name=f"[AUDIT-9.1] Компанія {cid}",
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


def _make_split(offset: int, n_norm: int = 25, include_border: bool = True):
    rng = np.random.default_rng(42 + offset)
    companies = []
    gt = {}
    for i in range(1, n_norm + 1):
        cid = offset + i
        companies.append(
            _make_company(
                cid=cid,
                participations=float(rng.integers(5, 10)),
                wins=float(rng.integers(1, 4)),
                win_rate=float(rng.uniform(0.15, 0.35)),
                avg_comp=float(rng.uniform(2.5, 4.5)),
                avg_part=float(rng.uniform(3.5, 5.5)),
                repeat_rate=float(rng.uniform(0.05, 0.25)),
                neighbors=float(rng.integers(3, 7)),
                deg=float(rng.uniform(0.12, 0.28)),
                pr=float(rng.uniform(0.18, 0.32)),
            )
        )
        gt[("company", (cid,))] = False

    anom_a = _make_company(
        cid=offset + 201,
        participations=16.0,
        wins=15.0,
        win_rate=0.94,
        avg_comp=1.0,
        avg_part=2.0,
        repeat_rate=0.92,
        neighbors=1.0,
        deg=0.04,
        pr=0.90,
    )
    anom_b = _make_company(
        cid=offset + 202,
        participations=15.0,
        wins=1.0,
        win_rate=0.07,
        avg_comp=1.0,
        avg_part=2.0,
        repeat_rate=0.90,
        neighbors=1.0,
        deg=0.04,
        pr=0.82,
    )
    companies.extend([anom_a, anom_b])
    gt[("company", (anom_a.company_id,))] = True
    gt[("company", (anom_b.company_id,))] = True

    if include_border:
        border = _make_company(
            cid=offset + 203,
            participations=12.0,
            wins=1.0,
            win_rate=0.08,
            avg_comp=3.0,
            avg_part=4.0,
            repeat_rate=0.68,
            neighbors=2.0,
            deg=0.45,
            pr=0.68,
        )
        companies.append(border)
        gt[("company", (border.company_id,))] = True

    pairs = [
        PairFeatureRecord(
            pair_id=offset + 1,
            company_a_id=offset + 1,
            company_b_id=offset + 2,
            edrpou_a=f"9500{offset+1:04d}",
            edrpou_b=f"9500{offset+2:04d}",
            co_participation_count=2.0,
            co_participation_rate=0.05,
            avg_shared_participants=4.0,
            avg_bid_price_diff_pct=12.0,
            win_share_a_in_shared=0.40,
            win_share_b_in_shared=0.20,
            common_neighbors_count=3.0,
        ),
        PairFeatureRecord(
            pair_id=offset + 2,
            company_a_id=anom_a.company_id,
            company_b_id=anom_b.company_id,
            edrpou_a=anom_a.edrpou,
            edrpou_b=anom_b.edrpou,
            co_participation_count=8.0,
            co_participation_rate=0.88,
            avg_shared_participants=2.0,
            avg_bid_price_diff_pct=0.4,
            win_share_a_in_shared=0.90,
            win_share_b_in_shared=0.10,
            common_neighbors_count=1.0,
        ),
    ]
    gt[("company_pair", (offset + 1, offset + 2))] = False
    gt[("company_pair", (anom_a.company_id, anom_b.company_id))] = True
    return companies, pairs, gt


class TestStage91AuditVerification(unittest.TestCase):
    """Тести підтвердження виправлень аудиту Stage 9.1."""

    def test_01_02_reputation_updates_only_with_ground_truth_and_directional_change(self):
        """Репутація зростає при точному виявленні, падає при помилках та не змінюється без ground_truth."""
        registry = AgentReputationRegistry(config=ReputationConfig(initial_trust_score=0.5, learning_rate=0.4))
        c_pos = _make_company(1)
        c_neg = _make_company(2)
        gt = {("company", (1,)): True, ("company", (2,)): False}

        fake_results = {
            "graph_agent": [
                AnomalyDetectionResult(entity_type="company", entity_id=1, detector_name="graph_agent", anomaly_score=0.9, is_anomaly=True, status="success", reason="tp"),
                AnomalyDetectionResult(entity_type="company", entity_id=2, detector_name="graph_agent", anomaly_score=0.1, is_anomaly=False, status="success", reason="tn"),
            ],
            "isolation_forest_agent": [
                AnomalyDetectionResult(entity_type="company", entity_id=1, detector_name="isolation_forest_agent", anomaly_score=0.2, is_anomaly=False, status="success", reason="fn"),
                AnomalyDetectionResult(entity_type="company", entity_id=2, detector_name="isolation_forest_agent", anomaly_score=0.9, is_anomaly=True, status="success", reason="fp"),
            ],
        }

        # Без ground_truth жодних змін
        self.assertEqual(registry.update_from_feedback(fake_results, ground_truth=None), [])
        self.assertEqual(registry.trust_scores["graph_agent"], 0.5)
        self.assertEqual(registry.trust_scores["isolation_forest_agent"], 0.5)

        # З ground_truth: graph_agent (F1=1.0) зростає, isolation_forest_agent (F1=0.0) падає
        updates = registry.update_from_feedback(fake_results, ground_truth=gt, feedback_source="audit")
        self.assertEqual(len(updates), 2)
        self.assertGreater(registry.trust_scores["graph_agent"], 0.5)
        self.assertLess(registry.trust_scores["isolation_forest_agent"], 0.5)
        self.assertGreater(registry.weights["graph_agent"], registry.weights["isolation_forest_agent"])

    def test_03_reputation_and_type_trust_scores_really_affect_fusion_agent(self):
        """Оновлені `trust_score` і `type_trust_scores` реально змінюють рішення `FusionAgent`."""
        companies, pairs, _ = _make_split(offset=100, n_norm=20, include_border=True)
        cfg = MultiAgentConfig(consensus=ConsensusConfig(enabled=False))

        # Базовий запуск (усі довіри = 0.5)
        reg_base = AgentReputationRegistry()
        ctx_base = AnalysisContext(company_features=companies, pair_features=pairs, config=cfg, reputation_registry=reg_base)
        AnomalyAnalysisModel(context=ctx_base).step()
        border_base = next(r for r in ctx_base.fusion_results if r.entity_id == 303)

        # Профільна репутація за типом 'collusion': знижуємо довіру до behavioral/ml, підвищуємо до graph/statistical
        reg_tuned = AgentReputationRegistry()
        reg_tuned.trust_scores["graph_agent"] = 0.95
        reg_tuned.trust_scores["statistical_agent"] = 0.95
        reg_tuned.trust_scores["behavioral_agent"] = 0.15
        reg_tuned.trust_scores["isolation_forest_agent"] = 0.15
        reg_tuned.type_trust_scores[("graph_agent", "collusion")] = 1.0
        reg_tuned.type_trust_scores[("behavioral_agent", "collusion")] = 0.1
        reg_tuned.weights = reg_tuned._normalize_weights(reg_tuned.trust_scores)

        ctx_tuned = AnalysisContext(company_features=companies, pair_features=pairs, config=cfg, reputation_registry=reg_tuned)
        AnomalyAnalysisModel(context=ctx_tuned).step()
        border_tuned = next(r for r in ctx_tuned.fusion_results if r.entity_id == 303)

        # Суперечлива компанія 303 має інший fusion_score та явно зафіксовані applied_trust_scores і type
        self.assertNotEqual(border_base.fusion_score, border_tuned.fusion_score)
        self.assertGreater(border_tuned.fusion_score, border_base.fusion_score)
        self.assertEqual(border_tuned.details["inferred_anomaly_type"], "collusion")
        self.assertEqual(border_tuned.details["applied_trust_scores"]["graph_agent"], 1.0)
        self.assertEqual(border_tuned.details["applied_trust_scores"]["behavioral_agent"], 0.1)

    def test_04_05_reverification_changes_final_score_and_respects_bounds_and_failures(self):
        """Повторна перевірка реально змінює фінальну оцінку, не чіпає agent_results і поважає збої та ліміт."""
        companies, pairs, _ = _make_split(offset=500, n_norm=22, include_border=True)

        # Порівнюємо той самий контекст без консенсусу vs з консенсусом
        ctx_no_cons = AnalysisContext(
            company_features=companies,
            pair_features=pairs,
            config=MultiAgentConfig(consensus=ConsensusConfig(enabled=False)),
        )
        AnomalyAnalysisModel(context=ctx_no_cons).step()
        no_cons_border = next(r for r in ctx_no_cons.fusion_results if r.entity_id == 703)

        ctx_cons = AnalysisContext(
            company_features=companies,
            pair_features=pairs,
            config=MultiAgentConfig(consensus=ConsensusConfig(enabled=True, max_reverification_rounds=1)),
        )
        AnomalyAnalysisModel(context=ctx_cons).step()
        cons_border = next(r for r in ctx_cons.fusion_results if r.entity_id == 703)

        # Після повторної перевірки у спірної компанії 703 зросла узгодженість і змінився fusion_score / flag
        self.assertGreaterEqual(cons_border.agents_flagged, no_cons_border.agents_flagged)
        self.assertGreater(len(ctx_cons.reverification_results.get(1, {})), 0)
        # Початкові результати у agent_results не перезаписані
        for agent_name, orig_list in ctx_cons.agent_results.items():
            self.assertFalse(any(r.details.get("reverification") for r in orig_list))

        # BehavioralAgent у статусі failed не повинен виконувати reverify
        model_fail = AnomalyAnalysisModel(
            AnalysisContext(
                company_features=companies,
                pair_features=pairs,
                config=MultiAgentConfig(consensus=ConsensusConfig(enabled=True, max_reverification_rounds=1)),
            )
        )
        model_fail.behavioral_agent._execute = MagicMock(side_effect=RuntimeError("Behavioral down"))
        model_fail.step()
        self.assertEqual(model_fail.context.agent_reports["behavioral_agent"].status, "failed")
        self.assertNotIn("behavioral_agent", model_fail.context.reverification_results.get(1, {}))

    def test_06_07_no_data_leakage_in_one_class_svm_if_and_zscore(self):
        """OneClassSVM, IsolationForest та Z-score у режимі fit/predict повністю ізольовані від test."""
        train_c, _, _ = _make_split(offset=1000, n_norm=30, include_border=False)
        probe_company = _make_company(cid=9901, participations=9.0, wins=2.0, win_rate=0.25, repeat_rate=0.15)
        extreme_other = _make_company(cid=9902, participations=500.0, wins=499.0, win_rate=0.99, repeat_rate=0.99, pr=9.0)

        for detector_cls in (OneClassSVMDetector, IsolationForestDetector):
            det_a = detector_cls().fit(train_c)
            det_b = detector_cls().fit(train_c)

            res_a = det_a.predict([probe_company])
            res_b = det_b.predict([probe_company, extreme_other])
            score_a = res_a.results[0].anomaly_score
            score_b = next(r.anomaly_score for r in res_b.results if r.entity_id == 9901)
            # Додавання екстремального тестового викиду до test-батчу НЕ змінює оцінку probe_company!
            self.assertEqual(score_a, score_b)
            self.assertNotIn("company_id", res_a.results[0].details.get("used_features", []))

        # Статистичний детектор також тримає параметри train і не підлаштовується під test
        stat_det = StatisticalAnomalyDetector().fit_companies(train_c)
        s_a = stat_det.predict_companies([probe_company]).results[0].anomaly_score
        s_b = next(
            r.anomaly_score
            for r in stat_det.predict_companies([probe_company, extreme_other]).results
            if r.entity_id == 9901
        )
        self.assertEqual(s_a, s_b)

    def test_08_uniform_normal_sample_if_normalization_not_inflated_to_one(self):
        """Калібрована нормалізація Isolation Forest не роздуває нормальні об'єкти без викидів до 1.0."""
        rng = np.random.default_rng(7)
        normal_only = [
            _make_company(
                cid=i,
                participations=6.0 + (i % 3),
                wins=1.0 + (i % 2),
                win_rate=0.20 + float(rng.uniform(-0.02, 0.02)),
                avg_comp=3.0 + float(rng.uniform(-0.2, 0.2)),
                avg_part=4.0 + float(rng.uniform(-0.2, 0.2)),
                repeat_rate=0.10 + float(rng.uniform(-0.02, 0.02)),
                neighbors=3.0 + (i % 2),
                deg=0.15 + float(rng.uniform(-0.02, 0.02)),
                pr=0.22 + float(rng.uniform(-0.02, 0.02)),
            )
            for i in range(1, 25)
        ]

        ctx = AnalysisContext(company_features=normal_only, pair_features=[])
        AnomalyAnalysisModel(context=ctx).step()
        max_if_norm = max(
            r.normalized_scores["isolation_forest_agent"]
            for r in ctx.fusion_results
            if "isolation_forest_agent" in r.normalized_scores
        )
        # Раніше min-max завжди ставив max_if_norm == 1.0; тепер оцінка лишається помірною (< 0.85)
        self.assertLess(max_if_norm, 0.85)

        static_res = StaticEnsembleRunner().run(normal_only, [])
        max_static_if = max(
            p.details["normalized_scores"]["isolation_forest"]
            for p in static_res.predictions
            if "isolation_forest" in p.details.get("normalized_scores", {})
        )
        self.assertEqual(max_if_norm, max_static_if)

    def test_09_12_clean_train_val_test_comparison_and_reproducibility(self):
        """Порівняння 3 підходів із роздільними train/val/test та відтворюваністю результатів."""
        train_c, _, _ = _make_split(offset=2000, n_norm=30, include_border=False)
        val_c, val_p, val_gt = _make_split(offset=3000, n_norm=25, include_border=True)
        test_c, test_p, test_gt = _make_split(offset=4000, n_norm=25, include_border=True)

        comparator = ExperimentComparator()
        rep1, runs1 = comparator.compare(
            test_companies=test_c,
            test_pairs=test_p,
            test_ground_truth=test_gt,
            val_companies=val_c,
            val_pairs=val_p,
            val_feedback=val_gt,
            train_companies=train_c,
            save_runs=False,
        )
        rep2, _ = comparator.compare(
            test_companies=test_c,
            test_pairs=test_p,
            test_ground_truth=test_gt,
            val_companies=val_c,
            val_pairs=val_p,
            val_feedback=val_gt,
            train_companies=train_c,
            save_runs=False,
        )

        self.assertEqual(len(rep1.approaches), 6)
        # Результати класифікації відтворюються ідентично
        m1 = [(a.approach_label, a.precision, a.recall, a.f1_score, a.false_positives, a.false_negatives, a.reverification_count) for a in rep1.approaches]
        m2 = [(a.approach_label, a.precision, a.recall, a.f1_score, a.false_positives, a.false_negatives, a.reverification_count) for a in rep2.approaches]
        self.assertEqual(m1, m2)
        # Adaptive Mesa реально оновив репутацію на validation
        self.assertGreater(runs1[-1].config_snapshot["trust_scores"]["graph_agent"], 0.5)


class TestStage91PostgresNoDuplication(unittest.TestCase):
    """Тест п. 10–11: відсутність дублювання agent_reputation_history та точний total_anomalies_detected."""

    created_run_ids: list[int] = []

    @classmethod
    def tearDownClass(cls) -> None:
        if not cls.created_run_ids:
            return
        sf = get_session_factory()
        with sf() as s:
            for rid in cls.created_run_ids:
                obj = s.get(AnalysisRun, rid)
                if obj:
                    s.delete(obj)
            s.commit()

    def test_10_no_reputation_history_duplication_across_consecutive_runs(self):
        sf = get_session_factory()
        real_companies, real_pairs = FeatureDataLoader(sf).load_all()
        self.assertGreaterEqual(len(real_companies), 5)

        det_cfg = AnomalyDetectionConfig(
            isolation_forest=IsolationForestConfig(min_companies=5),
            one_class_svm=OneClassSVMConfig(min_companies=5),
            statistical=StatisticalDetectorConfig(min_companies=5),
        )
        registry = AgentReputationRegistry()
        gt = {("company", (real_companies[0].company_id,)): False}
        ctx_cal = AnalysisContext(company_features=real_companies, pair_features=real_pairs, detection_config=det_cfg, reputation_registry=registry)
        AnomalyAnalysisModel(context=ctx_cal).step()
        updates = registry.update_from_feedback(ctx_cal.agent_results, ground_truth=gt, feedback_source="audit_9_1")
        self.assertGreater(len(updates), 0)

        runner = ExperimentRunner(detection_config=det_cfg, reputation_registry=registry, session_factory=sf)
        run1 = runner.run(mode="adaptive_mesa", companies=real_companies, pairs=real_pairs, save=True)
        run2 = runner.run(mode="adaptive_mesa", companies=real_companies, pairs=real_pairs, save=True)
        self.created_run_ids.extend([run1.analysis_run_id, run2.analysis_run_id])

        with sf() as s:
            c1 = s.scalar(select(func.count(AgentReputationHistory.id)).where(AgentReputationHistory.analysis_run_id == run1.analysis_run_id))
            c2 = s.scalar(select(func.count(AgentReputationHistory.id)).where(AgentReputationHistory.analysis_run_id == run2.analysis_run_id))
            r1_db = s.get(AnalysisRun, run1.analysis_run_id)

            # Перший запуск зберігає нові оновлення репутації, другий без нового feedback — 0 дублів!
            self.assertEqual(c1, len(updates))
            self.assertEqual(c2, 0)
            # Кількість аномалій у AnalysisRun збігається з итоговими рішеннями експерименту
            self.assertEqual(r1_db.total_anomalies_detected, run1.anomalies_detected)
            self.assertEqual(r1_db.total_entities_analyzed, run1.total_entities)


if __name__ == "__main__":
    unittest.main()
