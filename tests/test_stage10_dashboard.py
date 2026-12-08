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


if __name__ == "__main__":
    unittest.main()
