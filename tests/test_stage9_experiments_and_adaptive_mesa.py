"""Тести розширення Mesa (Етап 8+) та експериментального модуля порівняння режимів."""

import math
import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy import func, select

from src.agents import (
    AgentReputationRegistry,
    AnalysisContext,
    AnomalyAnalysisModel,
    ConsensusConfig,
    MultiAgentConfig,
    MultiAgentPipeline,
    ReputationConfig,
)
from src.anomaly_detection import (
    AnomalyDetectionConfig,
    AnomalyDetectionResult,
    CompanyFeatureRecord,
    DetectorRunSummary,
    FeatureDataLoader,
    IsolationForestConfig,
    OneClassSVMConfig,
    OneClassSVMDetector,
    PairFeatureRecord,
    StatisticalDetectorConfig,
)
from src.database.models import (
    AgentReputationHistory,
    AnalysisRun,
    AnomalyDetection,
    ConsensusEvent,
)
from src.database.postgres import get_session_factory
from src.experiments import (
    ExperimentComparator,
    ExperimentRunner,
    StaticEnsembleConfig,
    StaticEnsembleRunner,
)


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
        edrpou=f"9100{cid:04d}",
        name=f"[SYNTH-9] Компанія {cid}",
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


def _pair(
    pair_id: int,
    a_id: int,
    b_id: int,
    co_count: float = 5.0,
    co_rate: float = 0.80,
    avg_shared: float = 2.0,
    price_diff: float = 0.5,
    win_a: float = 0.90,
    win_b: float = 0.10,
    common_neighbors: float = 1.0,
) -> PairFeatureRecord:
    return PairFeatureRecord(
        pair_id=pair_id,
        company_a_id=a_id,
        company_b_id=b_id,
        edrpou_a=f"9100{a_id:04d}",
        edrpou_b=f"9100{b_id:04d}",
        co_participation_count=co_count,
        co_participation_rate=co_rate,
        avg_shared_participants=avg_shared,
        avg_bid_price_diff_pct=price_diff,
        win_share_a_in_shared=win_a,
        win_share_b_in_shared=win_b,
        common_neighbors_count=common_neighbors,
    )


def _build_synthetic_dataset(seed_offset: int = 0, include_anomalies: bool = True):
    """Формує синтетичну популяцію (звичайні компанії + чіткі аномальні профілі + пари)."""
    companies = []
    for i in range(1, 21):
        cid = seed_offset + i
        d = (i % 4) * 0.015
        companies.append(
            _company(
                cid=cid,
                participations=5.0 + (i % 3),
                wins=1.0 + (i % 2),
                win_rate=0.20 + d,
                avg_comp=3.0 + (i % 3) * 0.35,
                avg_part=4.0 + (i % 3) * 0.35,
                repeat_rate=0.10 + d,
                neighbors=3.0 + (i % 2),
                deg=0.15 + d,
                pr=0.22 + d,
            )
        )

    pairs = [
        _pair(
            seed_offset + 1,
            seed_offset + 1,
            seed_offset + 2,
            co_count=2.0,
            co_rate=0.05,
            avg_shared=4.0,
            price_diff=12.0,
            win_a=0.40,
            win_b=0.20,
            common_neighbors=3.0,
        ),
    ]
    ground_truth = {("company", (c.company_id,)): False for c in companies}
    ground_truth[("company_pair", (seed_offset + 1, seed_offset + 2))] = False

    if include_anomalies:
        anom_a = _company(
            cid=seed_offset + 101,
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
        anom_b = _company(
            cid=seed_offset + 102,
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
        pair_anom = _pair(
            seed_offset + 101,
            anom_a.company_id,
            anom_b.company_id,
            co_count=8.0,
            co_rate=0.88,
            avg_shared=2.0,
            price_diff=0.4,
            win_a=0.90,
            win_b=0.10,
            common_neighbors=1.0,
        )
        pairs.append(pair_anom)
        ground_truth[("company", (anom_a.company_id,))] = True
        ground_truth[("company", (anom_b.company_id,))] = True
        ground_truth[("company_pair", (anom_a.company_id, anom_b.company_id))] = True

    return companies, pairs, ground_truth


class TestStage9IndividualAndStaticEnsemble(unittest.TestCase):
    """Тести 1–5: Individual (IF, Graph, One-Class SVM) та Static Ensemble (Averaging, Voting)."""

    def test_01_individual_isolation_forest(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=1000)
        runner = ExperimentRunner()
        res = runner.run(mode="individual", detector="isolation_forest", companies=companies, pairs=pairs, save=False)

        self.assertEqual(res.mode, "individual")
        self.assertEqual(res.sub_mode, "isolation_forest")
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.reverification_count, 0)
        self.assertEqual(res.failed_detectors_count, 0)
        self.assertEqual(len(res.predictions), len(companies))
        anomalous_ids = {p.entity_id for p in res.predictions if p.is_anomaly}
        self.assertIn(1101, anomalous_ids)

    def test_02_individual_graph_detector(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=2000)
        runner = ExperimentRunner()
        res = runner.run(mode="individual", detector="graph_detector", companies=companies, pairs=pairs, save=False)

        self.assertEqual(res.mode, "individual")
        self.assertEqual(res.sub_mode, "graph_detector")
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.reverification_count, 0)
        self.assertEqual(len(res.predictions), len(companies) + len(pairs))
        pair_preds = {(p.company_a_id, p.company_b_id): p for p in res.predictions if p.entity_type == "company_pair"}
        self.assertTrue(pair_preds[(2101, 2102)].is_anomaly)
        self.assertFalse(pair_preds[(2001, 2002)].is_anomaly)

    def test_03_one_class_svm_detector_and_edge_cases(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=3000)
        runner = ExperimentRunner()
        res = runner.run(mode="individual", detector="one_class_svm", companies=companies, pairs=pairs, save=False)

        self.assertEqual(res.mode, "individual")
        self.assertEqual(res.sub_mode, "one_class_svm")
        self.assertEqual(res.status, "completed")
        for pred in res.predictions:
            self.assertGreaterEqual(pred.score, 0.0)
            self.assertLessEqual(pred.score, 1.0)
            self.assertNotIn("company_id", pred.details.get("used_features", []))

        # Недостатньо даних (< min_companies)
        detector = OneClassSVMDetector(OneClassSVMConfig(min_companies=15))
        small = detector.detect(companies[:5])
        self.assertEqual(small.status, "insufficient_data")
        self.assertTrue(all(r.status == "insufficient_data" for r in small.results))

        # NaN/Inf виключається без штучної імпутації
        nan_company = _company(cid=3999, win_rate=math.nan)
        mixed_summary = detector.detect(companies + [nan_company])
        self.assertEqual(mixed_summary.status, "success")
        by_id = {r.entity_id: r for r in mixed_summary.results}
        self.assertEqual(by_id[3999].status, "insufficient_data")

    def test_04_static_ensemble_averaging_normalization_and_no_mesa(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=4000)
        static_runner = StaticEnsembleRunner(StaticEnsembleConfig(method="averaging", anomaly_threshold=0.35))

        # Гарантуємо, що Mesa не використовується в Static Ensemble
        with patch("src.agents.model.AnomalyAnalysisModel", side_effect=AssertionError("Mesa must not be called")):
            res = static_runner.run(companies, pairs)

        self.assertEqual(res.mode, "static_ensemble")
        self.assertEqual(res.sub_mode, "averaging")
        self.assertEqual(res.reverification_count, 0)
        self.assertGreater(res.anomalies_detected, 0)
        by_cid = {p.entity_id: p for p in res.predictions if p.entity_type == "company"}
        self.assertTrue(by_cid[4101].is_anomaly)
        self.assertEqual(by_cid[4101].details["method"], "averaging")
        self.assertGreaterEqual(by_cid[4101].score, 0.0)
        self.assertLessEqual(by_cid[4101].score, 1.0)

    def test_05_static_ensemble_voting_ignores_insufficient_and_errors(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=5000)
        static_runner = StaticEnsembleRunner(StaticEnsembleConfig(method="voting", min_votes=2))

        # Симулюємо збій One-Class SVM та insufficient_data в Graph для першої компанії
        fake_svm_exc = RuntimeError("SVM synthetic crash")
        fake_graph_summary = DetectorRunSummary(
            detector_name="graph_detector",
            status="success",
            total_entities=len(companies),
            valid_entities=len(companies) - 1,
            anomalies_count=1,
            message="ok",
            results=[
                AnomalyDetectionResult(
                    entity_type="company",
                    entity_id=companies[0].company_id,
                    detector_name="graph_detector",
                    anomaly_score=0.0,
                    is_anomaly=False,
                    status="insufficient_data",
                    reason="Мало даних",
                )
            ]
            + [
                AnomalyDetectionResult(
                    entity_type="company",
                    entity_id=c.company_id,
                    detector_name="graph_detector",
                    anomaly_score=0.8 if c.company_id >= 5101 else 0.05,
                    is_anomaly=c.company_id >= 5101,
                    status="success",
                    reason="test",
                )
                for c in companies[1:]
            ],
        )

        with patch.object(static_runner.svm_detector, "detect", side_effect=fake_svm_exc), patch.object(
            static_runner.graph_detector, "detect", return_value=fake_graph_summary
        ):
            res = static_runner.run(companies, pairs)

        self.assertEqual(res.mode, "static_ensemble")
        self.assertEqual(res.sub_mode, "voting")
        self.assertEqual(res.failed_detectors_count, 1)
        self.assertIn("one_class_svm", res.errors)

        by_cid = {p.entity_id: p for p in res.predictions if p.entity_type == "company"}
        # Для компанії 5001: SVM впав, Graph = insufficient_data => лише 1 валідний детектор (IF)
        self.assertEqual(by_cid[5001].details["valid_detectors"], 1)
        # Для аномальної компанії 5101: IF + Graph голосують "за" (2 >= min_votes=2) навіть попри збій SVM
        self.assertTrue(by_cid[5101].is_anomaly)
        self.assertEqual(by_cid[5101].details["positive_votes"], 2)


class TestStage9ReputationConsensusAndFaultTolerance(unittest.TestCase):
    """Тести 6–12: довіра агентів, консенсус, ліміт переперевірок, збої та відтворюваність."""

    def test_06_trust_score_unchanged_without_feedback(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=6000)
        registry = AgentReputationRegistry(config=ReputationConfig(initial_trust_score=0.5))
        initial_trust = dict(registry.trust_scores)
        initial_weights = dict(registry.weights)

        ctx = AnalysisContext(company_features=companies, pair_features=pairs, reputation_registry=registry)
        AnomalyAnalysisModel(context=ctx).step()
        updates = registry.update_from_feedback(ctx.agent_results, ground_truth=None)

        self.assertEqual(updates, [])
        self.assertEqual(registry.trust_scores, initial_trust)
        self.assertEqual(registry.weights, initial_weights)
        self.assertEqual(registry.history, [])

    def test_07_trust_score_and_weights_update_on_verified_feedback_with_bounds(self):
        companies, pairs, gt = _build_synthetic_dataset(seed_offset=7000)
        rep_cfg = ReputationConfig(
            initial_trust_score=0.5,
            min_trust_score=0.1,
            max_trust_score=1.0,
            learning_rate=0.25,
            min_weight=0.15,
            max_weight=0.55,
        )
        registry = AgentReputationRegistry(config=rep_cfg)
        ctx = AnalysisContext(company_features=companies, pair_features=pairs, reputation_registry=registry)
        AnomalyAnalysisModel(context=ctx).step()

        typed_gt = {
            k: (v, "collusion" if v else "normal") for k, v in gt.items()
        }
        updates = registry.update_from_feedback(
            ctx.agent_results,
            ground_truth=typed_gt,
            feedback_source="audit_panel",
        )

        self.assertGreater(len(updates), 0)
        self.assertEqual(len(registry.history), len(updates))
        for agent_name, score in registry.trust_scores.items():
            self.assertGreaterEqual(score, rep_cfg.min_trust_score)
            self.assertLessEqual(score, rep_cfg.max_trust_score)
        for agent_name, weight in registry.weights.items():
            self.assertGreaterEqual(weight, rep_cfg.min_weight - 1e-6)
            self.assertLessEqual(weight, rep_cfg.max_weight + 1e-6)
        self.assertAlmostEqual(sum(registry.weights.values()), 1.0, places=4)
        self.assertTrue(any(k[1] == "collusion" for k in registry.type_trust_scores))

    def test_08_09_10_consensus_reverification_limit_and_preserve_initial_scores(self):
        # Створюємо суперечливу компанію: behavioral=0, ML=low, але repeat_rate=0.60 і z_max>2
        # Щоб гарантовано спричинити розходження між агентами та запуск консенсусу.
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=8000)
        borderline = _company(
            cid=8099,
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
        companies.append(borderline)

        # Раунд переперевірки дозволений (max=1)
        cfg_allow = MultiAgentConfig(consensus=ConsensusConfig(enabled=True, max_reverification_rounds=1))
        ctx_allow = AnalysisContext(company_features=companies, pair_features=pairs, config=cfg_allow)
        AnomalyAnalysisModel(context=ctx_allow).step()

        self.assertGreater(ctx_allow.reverification_round, 0)
        self.assertGreater(len(ctx_allow.consensus_events), 0)
        reverified_events = [e for e in ctx_allow.consensus_events if e.resolved_status == "reverified"]
        self.assertGreater(len(reverified_events), 0)
        # Початкові результати у ctx_allow.agent_results збережені без перезапису; повторні — окремо
        self.assertIn(1, ctx_allow.reverification_results)
        for ev in reverified_events:
            self.assertTrue(ev.initial_scores)
            self.assertTrue(ev.reverified_scores)
        # Початкова кількість результатів для сутності не дублюється в agent_results
        stat_8099 = [r for r in ctx_allow.agent_results["statistical_agent"] if r.entity_id == 8099]
        self.assertEqual(len(stat_8099), 1)

        # Перевірка обмеження лімітом: max_reverification_rounds = 0 => жодного раунду, статус skipped_limit
        cfg_limit = MultiAgentConfig(consensus=ConsensusConfig(enabled=True, max_reverification_rounds=0))
        ctx_limit = AnalysisContext(company_features=companies, pair_features=pairs, config=cfg_limit)
        AnomalyAnalysisModel(context=ctx_limit).step()

        self.assertEqual(ctx_limit.reverification_round, 0)
        self.assertFalse(ctx_limit.reverification_results)
        self.assertTrue(
            all(e.resolved_status == "skipped_limit" for e in ctx_limit.consensus_events)
        )

    def test_11_agent_failure_tolerance_without_breaking_pipeline(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=9000)
        ctx = AnalysisContext(company_features=companies, pair_features=pairs)
        model = AnomalyAnalysisModel(context=ctx)
        model.graph_agent.detector.detect = MagicMock(side_effect=RuntimeError("Graph crashed in test"))
        model.step()

        status = model.determine_overall_status()
        self.assertEqual(status, "partial")
        self.assertEqual(ctx.agent_reports["graph_agent"].status, "failed")
        self.assertEqual(ctx.agent_reports["behavioral_agent"].status, "completed")
        self.assertEqual(ctx.agent_reports["isolation_forest_agent"].status, "completed")
        self.assertEqual(ctx.agent_reports["statistical_agent"].status, "completed")
        self.assertEqual(ctx.agent_reports["fusion_agent"].status, "completed")
        self.assertGreater(len(ctx.fusion_results), 0)

    def test_12_reproducibility_with_same_seed_and_config(self):
        companies, pairs, _ = _build_synthetic_dataset(seed_offset=10000)
        runner_a = ExperimentRunner()
        runner_b = ExperimentRunner()

        res_a = runner_a.run(mode="adaptive_mesa", companies=companies, pairs=pairs, save=False)
        res_b = runner_b.run(mode="adaptive_mesa", companies=companies, pairs=pairs, save=False)

        scores_a = [(p.entity_type, p.entity_id, p.company_a_id, p.company_b_id, p.score, p.is_anomaly) for p in res_a.predictions]
        scores_b = [(p.entity_type, p.entity_id, p.company_a_id, p.company_b_id, p.score, p.is_anomaly) for p in res_b.predictions]
        self.assertEqual(scores_a, scores_b)
        self.assertEqual(res_a.reverification_count, res_b.reverification_count)


class TestStage9ComparatorAndPostgresPersistence(unittest.TestCase):
    """Тести 13–15: калібрування без витоку, порівняння з/без ground truth, запис у PostgreSQL."""

    created_run_ids: list[int] = []

    @classmethod
    def tearDownClass(cls) -> None:
        if not cls.created_run_ids:
            return
        session_factory = get_session_factory()
        with session_factory() as session:
            runs = session.scalars(select(AnalysisRun).where(AnalysisRun.id.in_(cls.created_run_ids))).all()
            for run in runs:
                session.delete(run)
            session.commit()

    def test_13_14_comparator_with_and_without_ground_truth_and_no_test_leakage(self):
        val_companies, val_pairs, val_gt = _build_synthetic_dataset(seed_offset=11000)
        test_companies, test_pairs, test_gt = _build_synthetic_dataset(seed_offset=12000)

        comparator = ExperimentComparator()

        # Перевіряємо калібрування на validation: жодного test entity key у val_gt
        self.assertTrue(set(val_gt.keys()).isdisjoint(set(test_gt.keys())))

        report_labeled, runs = comparator.compare(
            test_companies=test_companies,
            test_pairs=test_pairs,
            test_ground_truth=test_gt,
            val_companies=val_companies,
            val_pairs=val_pairs,
            val_feedback=val_gt,
            save_runs=False,
        )

        self.assertTrue(report_labeled.has_ground_truth)
        self.assertEqual(len(report_labeled.approaches), 6)
        self.assertEqual(len(runs), 6)
        for m in report_labeled.approaches:
            self.assertTrue(m.metrics_available)
            self.assertIsNotNone(m.precision)
            self.assertIsNotNone(m.recall)
            self.assertIsNotNone(m.f1_score)
            self.assertIsNotNone(m.pr_auc)
            self.assertIsNotNone(m.false_positives)
            self.assertIsNotNone(m.false_negatives)

        # Валідуємо виключення фейкових метрик без ground truth
        report_unlabeled, _ = comparator.compare(
            test_companies=test_companies,
            test_pairs=test_pairs,
            test_ground_truth=None,
            save_runs=False,
        )
        self.assertFalse(report_unlabeled.has_ground_truth)
        self.assertEqual(report_unlabeled.labeled_entities_count, 0)
        for m in report_unlabeled.approaches:
            self.assertFalse(m.metrics_available)
            self.assertIsNone(m.precision)
            self.assertIsNone(m.recall)
            self.assertIsNone(m.f1_score)
            self.assertIsNone(m.pr_auc)

    def test_15_postgres_persistence_modes_reputation_and_consensus(self):
        session_factory = get_session_factory()
        real_companies, real_pairs = FeatureDataLoader(session_factory).load_all()
        self.assertGreaterEqual(len(real_companies), 5)

        # Будуємо в пам'яті профілі з реальними company_id із PostgreSQL, не змінюючи таблицю companies
        in_memory_companies = []
        for idx, rc in enumerate(real_companies[:-1]):
            d = (idx % 4) * 0.015
            in_memory_companies.append(
                CompanyFeatureRecord(
                    company_id=rc.company_id,
                    edrpou=rc.edrpou,
                    name=rc.name,
                    total_participations=5.0 + (idx % 3),
                    total_wins=1.0 + (idx % 2),
                    win_rate=0.20 + d,
                    avg_competitors=3.0 + (idx % 3) * 0.35,
                    avg_tender_participants=4.0 + (idx % 3) * 0.35,
                    repeat_co_participation_rate=0.10 + d,
                    co_bidding_neighbors_count=3.0 + (idx % 2),
                    degree_centrality=0.15 + d,
                    pagerank=0.22 + d,
                )
            )
        border_rc = real_companies[-1]
        in_memory_companies.append(
            CompanyFeatureRecord(
                company_id=border_rc.company_id,
                edrpou=border_rc.edrpou,
                name=border_rc.name,
                total_participations=12.0,
                total_wins=1.0,
                win_rate=0.08,
                avg_competitors=3.0,
                avg_tender_participants=4.0,
                repeat_co_participation_rate=0.68,
                co_bidding_neighbors_count=2.0,
                degree_centrality=0.45,
                pagerank=0.68,
            )
        )
        gt = {("company", (c.company_id,)): False for c in in_memory_companies[:-1]}
        gt[("company", (border_rc.company_id,))] = True

        small_det_cfg = AnomalyDetectionConfig(
            isolation_forest=IsolationForestConfig(min_companies=5),
            one_class_svm=OneClassSVMConfig(min_companies=5),
            statistical=StatisticalDetectorConfig(min_companies=5),
        )
        registry = AgentReputationRegistry()
        ctx_cal = AnalysisContext(
            company_features=in_memory_companies,
            pair_features=real_pairs,
            detection_config=small_det_cfg,
            reputation_registry=registry,
        )
        AnomalyAnalysisModel(context=ctx_cal).step()
        registry.update_from_feedback(ctx_cal.agent_results, ground_truth=gt, feedback_source="stage9_test_cal")

        runner = ExperimentRunner(
            detection_config=small_det_cfg,
            reputation_registry=registry,
            session_factory=session_factory,
        )
        res_mesa = runner.run(mode="adaptive_mesa", companies=in_memory_companies, pairs=real_pairs, save=True)
        res_svm = runner.run(mode="individual", detector="one_class_svm", companies=in_memory_companies, pairs=real_pairs, save=True)
        res_avg = runner.run(mode="static_ensemble", ensemble_method="averaging", companies=in_memory_companies, pairs=real_pairs, save=True)

        self.assertIsNotNone(res_mesa.analysis_run_id)
        self.assertIsNotNone(res_svm.analysis_run_id)
        self.assertIsNotNone(res_avg.analysis_run_id)
        self.created_run_ids.extend([res_mesa.analysis_run_id, res_svm.analysis_run_id, res_avg.analysis_run_id])

        with session_factory() as session:
            mesa_run = session.scalar(select(AnalysisRun).where(AnalysisRun.id == res_mesa.analysis_run_id))
            svm_run = session.scalar(select(AnalysisRun).where(AnalysisRun.id == res_svm.analysis_run_id))
            avg_run = session.scalar(select(AnalysisRun).where(AnalysisRun.id == res_avg.analysis_run_id))

            self.assertEqual(mesa_run.execution_mode, "adaptive_mesa")
            self.assertEqual(mesa_run.sub_mode, "adaptive_consensus")
            self.assertGreaterEqual(mesa_run.runtime_seconds, 0.0)
            self.assertEqual(svm_run.execution_mode, "individual")
            self.assertEqual(svm_run.sub_mode, "one_class_svm")
            self.assertEqual(avg_run.execution_mode, "static_ensemble")
            self.assertEqual(avg_run.sub_mode, "averaging")

            rep_count = session.scalar(
                select(func.count(AgentReputationHistory.id)).where(
                    AgentReputationHistory.analysis_run_id == mesa_run.id
                )
            )
            cons_count = session.scalar(
                select(func.count(ConsensusEvent.id)).where(
                    ConsensusEvent.analysis_run_id == mesa_run.id
                )
            )
            det_count = session.scalar(
                select(func.count(AnomalyDetection.id)).where(
                    AnomalyDetection.analysis_run_id == mesa_run.id
                )
            )
            self.assertGreater(rep_count, 0)
            self.assertGreater(cons_count, 0)
            self.assertGreater(det_count, 0)


if __name__ == "__main__":
    unittest.main()
