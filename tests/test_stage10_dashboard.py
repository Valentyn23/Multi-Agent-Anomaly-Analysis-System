"""Тести Етапу 10: локальний графічний інтерфейс Plotly Dash, сервісний шар та callbacks."""

import unittest
from unittest.mock import MagicMock

from contextvars import copy_context
from dash._callback_context import context_value
from dash._utils import AttributeDict

from src.dashboard import DashboardDataService, create_app
from src.dashboard.callbacks import render_entity_explanation, render_overview_components
from src.dashboard.figures import (
    build_agent_scores_bar_figure,
    build_agent_weights_figure,
    build_comparison_metrics_figure,
    build_comparison_runtime_figure,
    build_reputation_history_figure,
)
from src.database.models import AnalysisRun
from src.database.postgres import get_session_factory


def _run_with_dash_trigger(trigger_id: str, fn, *args, **kwargs):
    def _wrapped():
        context_value.set(
            AttributeDict(
                triggered_inputs=[{"prop_id": f"{trigger_id}.n_clicks"}],
                triggered_id=trigger_id,
            )
        )
        return fn(*args, **kwargs)

    ctx = copy_context()
    return ctx.run(_wrapped)


class TestStage10DashboardServiceAndFigures(unittest.TestCase):
    """Модульні тести сервісного шару `DashboardDataService`, графіків Plotly та Dash layout/callbacks."""

    def test_01_dash_app_initialization_and_http_200(self):
        mock_health = MagicMock(return_value=MagicMock(all_available=False, services={}))
        service = DashboardDataService(health_checker=mock_health)
        app = create_app(service=service)

        client = app.server.test_client()
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Prozorro", resp.data)
        self.assertGreaterEqual(len(app.callback_map), 8)

    def test_02_synthetic_benchmark_execution_without_db_pollution(self):
        service = DashboardDataService()
        res_mesa = service.execute_analysis(
            source="synthetic",
            mode="adaptive_mesa",
            synthetic_seed=42,
        )
        self.assertTrue(res_mesa["is_synthetic"])
        self.assertIsNone(res_mesa["analysis_run_id"])
        self.assertEqual(res_mesa["mode"], "adaptive_mesa")
        self.assertGreater(res_mesa["total_entities"], 25)
        self.assertGreater(res_mesa["anomalies_detected"], 0)
        self.assertGreater(len(res_mesa["consensus_events"]), 0)

        border_row = next(r for r in res_mesa["entity_rows"] if r["entity_id"] == 3203)
        self.assertIn("applied_trust_scores", border_row)
        self.assertIn("effective_weights", border_row)
        self.assertTrue(border_row["detector_breakdown"])

        # Перевірка Static Ensemble Voting у синтетиці
        res_vote = service.execute_analysis(
            source="synthetic",
            mode="static_ensemble",
            ensemble_method="voting",
            min_votes=2,
            synthetic_seed=42,
        )
        self.assertEqual(res_vote["mode"], "static_ensemble")
        self.assertEqual(res_vote["sub_mode"], "voting")
        self.assertEqual(res_vote["reverification_count"], 0)

    def test_03_expert_feedback_updates_reputation_state(self):
        service = DashboardDataService()
        res_mesa = service.execute_analysis(source="synthetic", mode="adaptive_mesa", synthetic_seed=42)
        target_key = "company:3201"

        fb = service.submit_expert_feedback(
            entity_key_str=target_key,
            decision="anomaly",
            anomaly_type="collusion",
            current_run_payload=res_mesa,
        )
        self.assertEqual(fb["status"], "updated")
        self.assertGreater(len(fb["updates"]), 0)

        rep_state = service.get_reputation_and_consensus_state(current_run_payload=res_mesa)
        self.assertGreater(len(rep_state["history_rows"]), 0)
        self.assertTrue(any(row["anomaly_type"] == "collusion" for row in rep_state["type_trust_scores"]))

    def test_04_network_graph_elements_synthetic_and_focus_filter(self):
        service = DashboardDataService()
        res_mesa = service.execute_analysis(source="synthetic", mode="adaptive_mesa", synthetic_seed=42)

        # За замовчуванням ізольовані вузли приховані для чистого графа
        compact_graph = service.get_network_graph_elements(
            source="synthetic",
            current_run_payload=res_mesa,
            synthetic_seed=42,
            show_isolated=False,
        )
        self.assertEqual(compact_graph["backend"], "synthetic")
        self.assertEqual(compact_graph["nodes_count"], 4)
        self.assertGreater(compact_graph["isolated_hidden_count"], 20)

        full_graph = service.get_network_graph_elements(
            source="synthetic",
            current_run_payload=res_mesa,
            synthetic_seed=42,
            show_isolated=True,
        )
        self.assertGreater(full_graph["nodes_count"], 20)
        self.assertGreater(full_graph["edges_count"], 0)

        focused = service.get_network_graph_elements(
            source="synthetic",
            current_run_payload=res_mesa,
            focus_entity_key="company:3201",
            synthetic_seed=42,
        )
        self.assertEqual(focused["nodes_count"], 2)
        self.assertEqual(focused["edges_count"], 1)

    def test_05_comparison_synthetic_and_plotly_figures(self):
        service = DashboardDataService()
        comp_synth = service.run_comparison(source="synthetic", synthetic_seed=42)
        rep = comp_synth["report"]
        self.assertTrue(rep["has_ground_truth"])
        self.assertEqual(len(rep["approaches"]), 6)
        self.assertTrue(comp_synth.get("summary_conclusion"))

        # Перевірка побудови всіх графіків Plotly (порожні + заповнені)
        empty_figs = [
            build_agent_scores_bar_figure({}),
            build_agent_weights_figure({}, {}),
            build_reputation_history_figure([]),
            build_comparison_metrics_figure([], False),
            build_comparison_runtime_figure([]),
        ]
        for fig in empty_figs:
            self.assertIsNotNone(fig.to_dict())

        fig_metrics = build_comparison_metrics_figure(rep["approaches"], has_ground_truth=True)
        fig_runtime = build_comparison_runtime_figure(rep["approaches"])
        fig_weights = build_agent_weights_figure(service.reputation_registry.trust_scores, service.reputation_registry.weights)
        self.assertEqual(len(fig_metrics.data), 4)
        self.assertEqual(len(fig_runtime.data), 2)
        self.assertEqual(len(fig_weights.data), 2)

        # Без ground_truth графік не малює фальшиві Precision/Recall
        fig_no_gt = build_comparison_metrics_figure(rep["approaches"], has_ground_truth=False)
        self.assertEqual(len(fig_no_gt.data), 2)

    def test_06_render_helpers_and_callbacks_execution(self):
        service = DashboardDataService()
        overview_mock = {
            "all_services_available": True,
            "services": [{"name": "PostgreSQL", "is_available": True, "latency_ms": 2.5, "details": "ok"}],
            "counts": {"tenders": 3, "lots": 3, "companies": 11, "company_features": 11, "company_pair_features": 2, "analysis_runs": 1},
            "runs_history": [],
            "db_error": None,
            "sample_warning": "Мало компаній",
        }
        badges, stats, warns, runs_tbl, opts = render_overview_components(overview_mock)
        self.assertIsNotNone(badges)
        self.assertIsNotNone(stats)
        self.assertIsNotNone(warns)
        self.assertEqual(runs_tbl, [])
        self.assertEqual(opts, [])

        res_mesa = service.execute_analysis(source="synthetic", mode="adaptive_mesa", synthetic_seed=42)
        expl = render_entity_explanation(res_mesa["entity_rows"][0])
        self.assertIsNotNone(expl)
        self.assertIsNotNone(render_entity_explanation(None))

        app = create_app(service=service)
        # Викликаємо callback порівняння напряму через app.callback_map
        comp_cb = next(
            v["callback"].__wrapped__
            for v in app.callback_map.values()
            if "comparison-results-table.data" in str(v.get("output"))
        )
        comp_out = _run_with_dash_trigger("btn-run-comparison", comp_cb, 1, "synthetic", 42)
        self.assertEqual(len(comp_out[4]), 6)

        # Перевірка динамічного приховування полів керування (UX)
        ctrl_cb = next(
            v["callback"].__wrapped__
            for v in app.callback_map.values()
            if "col-min-votes.style" in str(v.get("output"))
        )
        _opts, sub_v, st_sub, st_votes, st_thr, st_seed = _run_with_dash_trigger(
            "run-mode-dropdown", ctrl_cb, "adaptive_mesa", "adaptive_consensus", "database"
        )
        self.assertEqual(sub_v, "adaptive_consensus")
        self.assertEqual(st_votes["display"], "none")
        self.assertEqual(st_thr["display"], "none")
        self.assertEqual(st_seed["display"], "none")

        # Перевірка SSL-контексту ProzorroClient (certifi / env)
        from src.collectors.prozorro_client import ProzorroClient

        client = ProzorroClient()
        self.assertIsNotNone(client._ssl_context)

    def test_08_explainability_bundle_synthetic_and_mesa_rationale(self):
        service = DashboardDataService()
        res_mesa = service.execute_analysis(source="synthetic", mode="adaptive_mesa", synthetic_seed=42)
        comp_row = next(r for r in res_mesa["entity_rows"] if r["entity_type"] == "company")

        bundle = service.get_entity_explainability_bundle(comp_row, is_synthetic=True)
        p_ctx = bundle["procurement_context"]
        human = bundle["human_explanation"]
        self.assertTrue(p_ctx["is_synthetic"])
        self.assertIn("SYNTHETIC BENCHMARK", p_ctx["synthetic_notice"])
        self.assertEqual(p_ctx["tenders"], [])
        self.assertTrue(human["headline"])
        self.assertTrue(human["summary"])
        self.assertGreater(len(human["key_reasons"]), 0)

        # Порядок секцій у картці: 1) текстове обґрунтування → 2) закупівлі → 3) технічні оцінки
        card = render_entity_explanation(comp_row, explainability_bundle=bundle)
        self.assertEqual(len(card.children), 3)
        self.assertIn("Конкретні закупівлі та ціни", str(card.children[1]))
        self.assertIn("Рішення моделей та агентів", str(card.children[2]))

        # Обґрунтування вибору Mesa на Вкладці 5
        comp_synth = service.run_comparison(source="synthetic", synthetic_seed=42)
        just = comp_synth["mesa_justification"]
        self.assertGreaterEqual(len(just["why_multi_agent"]), 4)
        self.assertGreaterEqual(len(just["why_mesa"]), 3)
        self.assertTrue(any("Adaptive Multi-Agent (Mesa)" in line for line in just["observed_evidence"]))

        app = create_app(service=service)
        comp_cb = next(
            v["callback"].__wrapped__
            for v in app.callback_map.values()
            if "comparison-mesa-rationale-box.children" in str(v.get("output"))
        )
        comp_out = _run_with_dash_trigger("btn-run-comparison", comp_cb, 1, "synthetic", 42)
        self.assertEqual(len(comp_out), 6)
        self.assertIn("Mesa 3.5.4", str(comp_out[5]))

    def test_08b_procurement_context_company_pair_affiliations_in_memory_db(self):
        """Повна перевірка SQL-запитів контексту закупівель, ставок, контрактів та афілійованості (без Docker)."""
        from datetime import datetime, timezone
        from decimal import Decimal
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from src.database.models import (
            Address,
            Base,
            Bid,
            Company,
            CompanyFeatures,
            CompanyOfficer,
            CompanyPairFeatures,
            Contract,
            Lot,
            Person,
            ProcuringEntity,
            Tender,
        )

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        sf = sessionmaker(bind=engine)
        now = datetime.now(timezone.utc)

        with sf() as s:
            addr = Address(full_address="м. Київ, вул. Хрещатик, 1", country_name="Україна")
            s.add(addr)
            s.flush()

            pe = ProcuringEntity(edrpou="11111111", name="КП Міськбуд", address_id=addr.id)
            c1 = Company(edrpou="22222222", name="ТОВ Альфа Сервіс", legal_address_id=addr.id)
            c2 = Company(edrpou="33333333", name="ТОВ Бета Постач", legal_address_id=addr.id)
            person = Person(full_name="Іваненко Іван Іванович")
            s.add_all([pe, c1, c2, person])
            s.flush()

            s.add_all(
                [
                    CompanyOfficer(company_id=c1.id, person_id=person.id, role="director", is_active=True),
                    CompanyOfficer(company_id=c2.id, person_id=person.id, role="founder", is_active=True),
                ]
            )

            t1 = Tender(
                prozorro_id="UA-2026-01-10-000111-a",
                title="Капітальний ремонт дорожнього покриття",
                status="complete",
                procurement_method="open",
                expected_value=Decimal("1000000.00"),
                currency="UAH",
                cpv_code="45233142-6",
                date_created=now,
                procuring_entity_id=pe.id,
            )
            t2 = Tender(
                prozorro_id="UA-2026-01-15-000222-a",
                title="Пряма закупівля матеріалів",
                status="complete",
                procurement_method="limited",
                expected_value=Decimal("150000.00"),
                currency="UAH",
                cpv_code="44113620-7",
                date_created=now,
                procuring_entity_id=pe.id,
            )
            s.add_all([t1, t2])
            s.flush()

            lot1 = Lot(
                prozorro_id="lot-001",
                tender_id=t1.id,
                title="Ділянка №1",
                status="complete",
                expected_value=Decimal("500000.00"),
                currency="UAH",
            )
            s.add(lot1)
            s.flush()

            s.add_all(
                [
                    Bid(
                        prozorro_id="bid-1",
                        tender_id=t1.id,
                        lot_id=lot1.id,
                        company_id=c1.id,
                        amount=Decimal("490000.00"),
                        currency="UAH",
                        status="active",
                        is_winner=True,
                        submitted_at=now,
                    ),
                    Bid(
                        prozorro_id="bid-2",
                        tender_id=t1.id,
                        lot_id=lot1.id,
                        company_id=c2.id,
                        amount=Decimal("495000.00"),
                        currency="UAH",
                        status="active",
                        is_winner=False,
                        submitted_at=now,
                    ),
                    Contract(
                        prozorro_id="ctr-1",
                        tender_id=t1.id,
                        lot_id=lot1.id,
                        supplier_company_id=c1.id,
                        procuring_entity_id=pe.id,
                        amount=Decimal("490000.00"),
                        currency="UAH",
                        status="active",
                    ),
                    Contract(
                        prozorro_id="ctr-2",
                        tender_id=t2.id,
                        lot_id=None,
                        supplier_company_id=c1.id,
                        procuring_entity_id=pe.id,
                        amount=Decimal("148000.00"),
                        currency="UAH",
                        status="active",
                    ),
                    CompanyFeatures(
                        company_id=c1.id,
                        total_participations=4,
                        total_wins=4,
                        win_rate=1.0,
                        avg_competitors=1.0,
                        avg_tender_participants=2.0,
                        repeat_co_participation_rate=0.75,
                        co_bidding_neighbors_count=1,
                        degree_centrality=0.2,
                        pagerank=0.5,
                        computed_at=now,
                    ),
                    CompanyPairFeatures(
                        company_a_id=min(c1.id, c2.id),
                        company_b_id=max(c1.id, c2.id),
                        co_participation_count=3,
                        co_participation_rate=0.75,
                        avg_shared_participants=2.0,
                        avg_bid_price_diff_pct=1.01,
                        win_share_a_in_shared=1.0,
                        win_share_b_in_shared=0.0,
                        common_neighbors_count=1,
                        computed_at=now,
                    ),
                ]
            )
            s.commit()
            c1_id, c2_id = c1.id, c2.id

        svc = DashboardDataService(session_factory=sf)
        comp_row = {
            "entity_key": f"company:{c1_id}",
            "entity_type": "company",
            "entity_id": c1_id,
            "label": "ТОВ Альфа Сервіс (ЄДРПОУ 22222222)",
            "score": 0.82,
            "risk_level": "high",
            "status": "success",
            "agreement_ratio": 0.75,
            "normalized_scores": {"behavioral_agent": 0.8, "graph_agent": 0.7},
            "applied_trust_scores": {"behavioral_agent": 0.5, "graph_agent": 0.5},
            "effective_weights": {"behavioral_agent": 0.25, "graph_agent": 0.25},
            "detector_breakdown": {},
            "reason": "Виявлено індикатори",
        }
        comp_bundle = svc.get_entity_explainability_bundle(comp_row, is_synthetic=False)
        p_ctx = comp_bundle["procurement_context"]
        self.assertEqual(len(p_ctx["tenders"]), 2)
        prozorro_ids = {t["prozorro_id"] for t in p_ctx["tenders"]}
        self.assertIn("UA-2026-01-10-000111-a", prozorro_ids)
        self.assertIn("UA-2026-01-15-000222-a", prozorro_ids)
        self.assertEqual(len(p_ctx["affiliations"]["shared_address_companies"]), 1)
        self.assertEqual(len(p_ctx["affiliations"]["shared_officer_companies"]), 1)

        reasons_joined = " ".join(comp_bundle["human_explanation"]["key_reasons"])
        self.assertIn("Спільна юридична адреса", reasons_joined)
        self.assertIn("Іваненко Іван Іванович", reasons_joined)
        self.assertIn("UA-2026-01", comp_bundle["human_explanation"]["summary"])

        card_comp = render_entity_explanation(comp_row, explainability_bundle=comp_bundle)
        self.assertIn("UA-2026-01-10-000111-a", str(card_comp))
        self.assertIn("КП Міськбуд", str(card_comp))

        pair_row = {
            "entity_key": f"company_pair:{min(c1_id, c2_id)}:{max(c1_id, c2_id)}",
            "entity_type": "company_pair",
            "company_a_id": min(c1_id, c2_id),
            "company_b_id": max(c1_id, c2_id),
            "label": "Пара 22222222 ↔ 33333333",
            "score": 0.85,
            "risk_level": "high",
            "status": "success",
            "agreement_ratio": 1.0,
            "normalized_scores": {"graph_agent": 0.85},
            "detector_breakdown": {},
            "reason": "Підозріла пара",
        }
        pair_bundle = svc.get_entity_explainability_bundle(pair_row, is_synthetic=False)
        pair_ctx = pair_bundle["procurement_context"]
        self.assertEqual(len(pair_ctx["shared_tenders"]), 1)
        st = pair_ctx["shared_tenders"][0]
        self.assertEqual(st["prozorro_id"], "UA-2026-01-10-000111-a")
        self.assertAlmostEqual(st["price_diff_pct"], 1.01, places=2)
        self.assertIn("22222222", st["winner_label"])
        self.assertIsNotNone(pair_ctx["affiliations"]["shared_address"])
        self.assertEqual(len(pair_ctx["affiliations"]["shared_officers"]), 1)

        card_pair = render_entity_explanation(pair_row, explainability_bundle=pair_bundle)
        self.assertIn("490 000.00 UAH", str(card_pair))
        self.assertIn("495 000.00 UAH", str(card_pair))

    def test_08c_shared_contact_and_sync_bid_features_and_explanation(self):
        from contextlib import contextmanager
        from datetime import datetime, timedelta, timezone
        from decimal import Decimal
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from src.anomaly_detection.data_loader import FeatureDataLoader
        from src.anomaly_detection.graph_detector import GraphAnomalyDetector
        from src.database.models import Base, Bid, Company, CompanyPairFeatures, ProcuringEntity, Tender
        from src.features.competitive_features import compute_competitive_features

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        sf = sessionmaker(bind=engine)
        t0 = datetime(2026, 5, 10, 10, 0, tzinfo=timezone.utc)

        with sf() as s:
            pe = ProcuringEntity(edrpou="11110000", name="Замовник Тест")
            c1 = Company(
                edrpou="44440001",
                name="ТОВ Спільний Контакт 1",
                status="active",
                contact_phone="380501234567",
                contact_email="same@firm.ua",
            )
            c2 = Company(
                edrpou="44440002",
                name="ТОВ Спільний Контакт 2",
                status="active",
                contact_phone="380501234567",
                contact_email="same@firm.ua",
            )
            s.add_all([pe, c1, c2])
            s.flush()

            tender = Tender(
                prozorro_id="UA-2026-05-10-000001-a",
                title="Капітальний ремонт дороги",
                status="complete",
                procurement_method="open",
                expected_value=Decimal("1000000.00"),
                currency="UAH",
                cpv_code="45233142-6",
                date_created=t0,
                procuring_entity_id=pe.id,
            )
            s.add(tender)
            s.flush()

            s.add_all([
                Bid(
                    prozorro_id="b-sync-1",
                    tender_id=tender.id,
                    company_id=c1.id,
                    amount=Decimal("980000.00"),
                    currency="UAH",
                    status="active",
                    is_winner=True,
                    submitted_at=t0,
                ),
                Bid(
                    prozorro_id="b-sync-2",
                    tender_id=tender.id,
                    company_id=c2.id,
                    amount=Decimal("985000.00"),
                    currency="UAH",
                    status="active",
                    is_winner=False,
                    submitted_at=t0 + timedelta(minutes=7),
                ),
            ])
            s.flush()

            comp_feats = compute_competitive_features(s)
            a_id, b_id = sorted((c1.id, c2.id))
            metrics = comp_feats[(a_id, b_id)]
            self.assertEqual(metrics["shared_contact_count"], 2)
            self.assertEqual(metrics["sync_bid_count"], 1)

            s.add(
                CompanyPairFeatures(
                    company_a_id=a_id,
                    company_b_id=b_id,
                    co_participation_count=metrics["co_participation_count"],
                    co_participation_rate=metrics["co_participation_rate"],
                    avg_shared_participants=metrics["avg_shared_participants"],
                    avg_bid_price_diff_pct=metrics["avg_bid_price_diff_pct"],
                    win_share_a_in_shared=metrics["win_share_a_in_shared"],
                    win_share_b_in_shared=metrics["win_share_b_in_shared"],
                    common_neighbors_count=0,
                    shared_contact_count=metrics["shared_contact_count"],
                    sync_bid_count=metrics["sync_bid_count"],
                    computed_at=t0,
                )
            )
            s.commit()

            pair_records = FeatureDataLoader.fetch_pair_features(s)
            summary = GraphAnomalyDetector().detect([], pair_records)
            self.assertEqual(summary.anomalies_count, 1)
            rules = summary.results[0].details["triggered_rules"]
            self.assertIn("SHARED_CONTACT_POINT", rules)
            self.assertIn("SYNCHRONIZED_BID_SUBMISSION", rules)

        @contextmanager
        def _broken_neo4j():
            raise RuntimeError("Neo4j offline in unit test")
            yield  # pragma: no cover

        svc = DashboardDataService(session_factory=sf, neo4j_session_ctx=_broken_neo4j)
        graph_data = svc.get_network_graph_elements(source="database")
        self.assertEqual(graph_data["backend"], "postgresql_fallback")
        edge_types = {e["data"].get("edge_type") for e in graph_data["elements"] if "source" in e["data"]}
        self.assertIn("SAME_CONTACT", edge_types)

        pair_row = {
            "entity_key": f"company_pair:{a_id}:{b_id}",
            "entity_type": "company_pair",
            "company_a_id": a_id,
            "company_b_id": b_id,
            "label": "Пара 44440001 ↔ 44440002",
            "score": 0.8,
            "risk_level": "high",
            "status": "success",
            "detector_breakdown": {},
        }
        bundle = svc.get_entity_explainability_bundle(pair_row, is_synthetic=False)
        reasons_txt = " ".join(bundle["human_explanation"]["key_reasons"])
        self.assertIn("380501234567", reasons_txt)
        self.assertIn("15 хвилин", reasons_txt)
        self.assertTrue(bundle["procurement_context"]["shared_tenders"][0]["is_sync_bid"])


class TestStage10DashboardPostgresIntegration(unittest.TestCase):
    """Інтеграційні тести взаємодії дашборду з PostgreSQL і Neo4j."""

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

    def test_07_real_db_overview_run_load_graph_and_honest_comparison(self):
        service = DashboardDataService()
        overview = service.get_system_overview()
        self.assertIsNone(overview["db_error"])
        self.assertGreater(overview["counts"]["companies"], 0)

        # Запуск на реальній БД у режимі adaptive_mesa із пресетом малого датасету
        payload = service.execute_analysis(
            source="database",
            mode="adaptive_mesa",
            sensitivity_preset="small_dataset",
        )
        self.assertFalse(payload["is_synthetic"])
        self.assertIsNotNone(payload["analysis_run_id"])
        self.created_run_ids.append(payload["analysis_run_id"])

        # Завантаження збереженого AnalysisRun
        loaded = service.load_saved_run(payload["analysis_run_id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["analysis_run_id"], payload["analysis_run_id"])
        self.assertGreater(len(loaded["entity_rows"]), 0)

        # Граф зв'язків із Neo4j (або PostgreSQL fallback)
        graph_data = service.get_network_graph_elements(source="database", current_run_payload=loaded)
        self.assertIn(graph_data["backend"], ("neo4j", "postgresql_fallback"))
        self.assertGreater(graph_data["nodes_count"], 0)

        # Порівняння на реальній БД без ground_truth не вигадує метрик
        comp_db = service.run_comparison(source="database")
        self.assertFalse(comp_db["report"]["has_ground_truth"])
        for approach in comp_db["report"]["approaches"]:
            self.assertFalse(approach["metrics_available"])
            self.assertIsNone(approach["precision"])
        db_evidence = " ".join(comp_db["mesa_justification"]["observed_evidence"])
        self.assertIn("ground_truth", db_evidence)

    def test_09_real_db_procurement_context_for_company_and_pair(self):
        service = DashboardDataService()
        payload = service.execute_analysis(
            source="database",
            mode="adaptive_mesa",
            sensitivity_preset="small_dataset",
        )
        self.created_run_ids.append(payload["analysis_run_id"])

        company_rows = [r for r in payload["entity_rows"] if r["entity_type"] == "company"]
        pair_rows = [r for r in payload["entity_rows"] if r["entity_type"] == "company_pair"]
        self.assertGreater(len(company_rows), 0)
        self.assertGreater(len(pair_rows), 0)

        # Знаходимо реальну компанію з тендерами/контрактами у PostgreSQL
        found_company_bundle = None
        for row in company_rows:
            b = service.get_entity_explainability_bundle(row, is_synthetic=False)
            if b["procurement_context"].get("tenders"):
                found_company_bundle = (row, b)
                break
        self.assertIsNotNone(found_company_bundle)
        comp_row, comp_bundle = found_company_bundle
        first_tender = comp_bundle["procurement_context"]["tenders"][0]
        for field in ("prozorro_id", "title", "cpv_code", "procuring_entity_name", "expected_value_fmt", "bid_amount_fmt", "contract_amount_fmt"):
            self.assertIn(field, first_tender)
            self.assertTrue(str(first_tender[field]))
        self.assertTrue(comp_bundle["human_explanation"]["summary"])
        self.assertGreater(len(comp_bundle["human_explanation"]["key_reasons"]), 0)
        rendered_comp = render_entity_explanation(comp_row, explainability_bundle=comp_bundle)
        self.assertIn(first_tender["prozorro_id"], str(rendered_comp))

        # Знаходимо реальну пару компаній зі спільними торгами у PostgreSQL
        found_pair_bundle = None
        for prow in pair_rows:
            pb = service.get_entity_explainability_bundle(prow, is_synthetic=False)
            if pb["procurement_context"].get("shared_tenders"):
                found_pair_bundle = (prow, pb)
                break
        self.assertIsNotNone(found_pair_bundle)
        pair_row, pair_bundle = found_pair_bundle
        shared_t = pair_bundle["procurement_context"]["shared_tenders"][0]
        for field in ("prozorro_id", "title", "bid_a_fmt", "bid_b_fmt", "price_diff_pct", "winner_label"):
            self.assertIn(field, shared_t)
        rendered_pair = render_entity_explanation(pair_row, explainability_bundle=pair_bundle)
        self.assertIn(shared_t["prozorro_id"], str(rendered_pair))


if __name__ == "__main__":
    unittest.main()
