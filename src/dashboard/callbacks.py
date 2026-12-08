"""Callback-обробники Plotly Dash дашборду з дружнім UX та автозавантаженням (Етап 10)."""

from typing import Any, Dict, List, Optional, Tuple

from dash import Input, Output, State, ctx, html, no_update
import dash_bootstrap_components as dbc

from src.dashboard.data_service import DashboardDataService
from src.dashboard.figures import (
    AGENT_DISPLAY_NAMES,
    build_agent_scores_bar_figure,
    build_agent_weights_figure,
    build_comparison_metrics_figure,
    build_comparison_runtime_figure,
    build_reputation_history_figure,
)

RISK_LABELS_UA: Dict[str, str] = {
    "high": "Високий ризик",
    "medium": "Середній ризик",
    "low": "Низький ризик (норма)",
    "insufficient_data": "Мало даних",
}

MODE_LABELS_UA: Dict[str, str] = {
    "adaptive_mesa": "Мультиагентна система (Mesa)",
    "static_ensemble": "Статичний ансамбль",
    "individual": "Окремий алгоритм",
    "standard": "Базовий запуск",
}


def _fmt_scores_inline(scores: Optional[Dict[str, Any]]) -> str:
    if not scores:
        return "—"
    return " | ".join(f"{AGENT_DISPLAY_NAMES.get(k, k)}: {float(v):.2f}" for k, v in scores.items())


def render_overview_components(
    overview: Dict[str, Any],
) -> Tuple[Any, Any, Any, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Форматує блок стану сервісів БД та таблицю попередніх запусків."""
    service_badges = [
        dbc.Badge(
            f"{srv['name']}: {'Онлайн' if srv['is_available'] else 'Недоступно'} ({srv['latency_ms']:.0f} мс)",
            color="success" if srv["is_available"] else "danger",
            className="me-2 mb-1 p-2",
        )
        for srv in overview.get("services", [])
    ]

    counts = overview.get("counts", {})
    stats_line = html.Div(
        [
            html.Span(f"Тендерів: {counts.get('tenders', 0)}", className="me-3 fw-semibold"),
            html.Span(f"Лотів: {counts.get('lots', 0)}", className="me-3 fw-semibold"),
            html.Span(f"Компаній: {counts.get('companies', 0)}", className="me-3 fw-semibold"),
            html.Span(f"Ознак компаній: {counts.get('company_features', 0)}", className="me-3"),
            html.Span(f"Ознак пар: {counts.get('company_pair_features', 0)}"),
        ],
        className="small text-secondary mt-1",
    )

    warnings = []
    if overview.get("db_error"):
        warnings.append(dbc.Alert(f"Помилка підключення до БД: {overview['db_error']}", color="danger", className="mb-1 py-2 small"))
    if overview.get("sample_warning"):
        warnings.append(
            dbc.Alert(
                [
                    html.Strong("Мала кількість даних у БД: "),
                    overview["sample_warning"],
                ],
                color="warning",
                className="mb-0 py-2 small",
            )
        )

    runs_history = list(overview.get("runs_history") or [])
    selector_options = [
        {
            "label": (
                f"Перевірка #{r['id']} — {MODE_LABELS_UA.get(r['execution_mode'], r['execution_mode'])} "
                f"({r['sub_mode']}) • Ризиків: {r['total_anomalies_detected']} • {r['started_at']}"
            ),
            "value": r["id"],
        }
        for r in runs_history
    ]
    return html.Div(service_badges), stats_line, html.Div(warnings), runs_history, selector_options


def render_entity_explanation(entity_row: Optional[Dict[str, Any]]) -> Any:
    """Форматує зрозумілу картку пояснення результату по обраній компанії або парі."""
    if not entity_row:
        return dbc.Alert(
            "Оберіть будь-який рядок у таблиці зліва — тут з'явиться детальне пояснення голосів агентів.",
            color="light",
            className="mb-2 border",
        )

    risk = entity_row.get("risk_level", "insufficient_data")
    risk_ua = RISK_LABELS_UA.get(risk, risk)
    badge_color = {"high": "danger", "medium": "warning", "low": "success"}.get(risk, "secondary")

    breakdown = entity_row.get("detector_breakdown") or {}
    applied_trusts = entity_row.get("applied_trust_scores") or {}
    norm_scores = entity_row.get("normalized_scores") or {}

    table_rows = []
    for name, data in sorted(breakdown.items()):
        clean_name = name.replace(" (reverify)", "")
        pretty_name = AGENT_DISPLAY_NAMES.get(clean_name, clean_name)
        if "(reverify)" in name:
            pretty_name += " (переперевірка)"

        st = data.get("status", "")
        is_anom = bool(data.get("is_anomaly"))
        verdict = (
            dbc.Badge("Виявлено ризик", color="danger")
            if is_anom
            else (
                dbc.Badge("Норма", color="success")
                if st == "success"
                else dbc.Badge("Потрібно більше торгів", color="secondary")
            )
        )
        trust_val = applied_trusts.get(clean_name)
        score_shown = norm_scores.get(clean_name, data.get("anomaly_score"))
        reason_txt = str(data.get("reason", ""))
        if st == "insufficient_data":
            reason_txt = f"{reason_txt} Оцінку сформовано іншими активними агентами."
        table_rows.append(
            html.Tr(
                [
                    html.Td(pretty_name, className="fw-semibold"),
                    html.Td(verdict),
                    html.Td(f"{float(score_shown):.2f}" if (st == "success" and score_shown is not None) else "—"),
                    html.Td(f"{float(trust_val):.2f}" if trust_val is not None else "—"),
                    html.Td(reason_txt, className="text-muted"),
                ]
            )
        )

    consensus_ev = entity_row.get("consensus_event")
    consensus_block = None
    if consensus_ev:
        consensus_block = dbc.Alert(
            [
                html.Strong("Спрацювала повторна перевірка (Консенсус): "),
                html.Div(str(consensus_ev.get("trigger_reason", "")), className="small mt-1"),
                html.Div(f"ДО переперевірки: {_fmt_scores_inline(consensus_ev.get('initial_scores'))}", className="small mt-1"),
                html.Div(f"ПІСЛЯ переперевірки: {_fmt_scores_inline(consensus_ev.get('reverified_scores'))}", className="small fw-semibold"),
            ],
            color="warning",
            className="mt-2 mb-2 py-2",
        )

    agreement = entity_row.get("agreement_ratio")
    agreement_txt = f" • Погодженість агентів: {int(round(float(agreement) * 100))}%" if agreement is not None else ""

    return html.Div(
        [
            html.Div(
                [
                    html.H5(entity_row.get("label", ""), className="mb-1"),
                    dbc.Badge(risk_ua, color=badge_color, className="me-2 px-2 py-1"),
                    html.Span(f"Бал ризику: {entity_row.get('score')}{agreement_txt}", className="small text-secondary fw-semibold"),
                ],
                className="mb-2",
            ),
            dbc.Alert(entity_row.get("reason", ""), color="light", className="py-2 mb-2 border small"),
            consensus_block,
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Агент / Детектор"),
                                html.Th("Вердикт"),
                                html.Th("Бал"),
                                html.Th("Довіра"),
                                html.Th("Пояснення"),
                            ]
                        )
                    ),
                    html.Tbody(table_rows),
                ],
                className="agent-table",
            )
            if table_rows
            else html.Div("Деталізація по агентах відсутня.", className="text-muted small"),
        ]
    )


def register_callbacks(app: Any, service: DashboardDataService) -> None:
    """Реєструє всі callback-обробники Dash на екземплярі додатка."""

    @app.callback(
        Output("run-submode-dropdown", "options"),
        Output("run-submode-dropdown", "value"),
        Output("col-submode", "style"),
        Output("col-min-votes", "style"),
        Output("col-threshold", "style"),
        Output("col-seed", "style"),
        Input("run-mode-dropdown", "value"),
        Input("run-submode-dropdown", "value"),
        Input("run-source-dropdown", "value"),
    )
    def sync_runner_controls(mode: str, current_submode: str, source: str):
        trig = ctx.triggered_id
        hide = {"display": "none"}
        show = {"display": "block"}

        if mode == "individual":
            opts = [
                {"label": "Isolation Forest (ML дерева ізоляції)", "value": "isolation_forest"},
                {"label": "Graph Analysis (граф зв'язків і пар)", "value": "graph_detector"},
                {"label": "One-Class SVM (ML гіперповерхня)", "value": "one_class_svm"},
            ]
            sub_val = current_submode if (trig != "run-mode-dropdown" and current_submode in {"isolation_forest", "graph_detector", "one_class_svm"}) else "isolation_forest"
            col_sub, col_votes, col_thr = show, hide, hide
        elif mode == "static_ensemble":
            opts = [
                {"label": "Averaging (усереднення оцінок 3 методів)", "value": "averaging"},
                {"label": "Voting (голосування більшості)", "value": "voting"},
            ]
            sub_val = current_submode if (trig != "run-mode-dropdown" and current_submode in {"averaging", "voting"}) else "averaging"
            col_sub = show
            col_votes = show if sub_val == "voting" else hide
            col_thr = show if sub_val == "averaging" else hide
        else:
            opts = [{"label": "Консенсус і довіра агентів (Mesa)", "value": "adaptive_consensus"}]
            sub_val = "adaptive_consensus"
            col_sub, col_votes, col_thr = hide, hide, hide

        col_seed = show if source == "synthetic" else hide
        return opts, sub_val, col_sub, col_votes, col_thr, col_seed

    @app.callback(
        Output("health-services-container", "children"),
        Output("dataset-stats-container", "children"),
        Output("dataset-warning-container", "children"),
        Output("saved-runs-table", "data"),
        Output("saved-run-selector", "options"),
        Output("kpi-db-card", "children"),
        Input("btn-refresh-overview", "n_clicks"),
        Input("store-overview-tick", "data"),
    )
    def refresh_system_overview(_n_clicks: Optional[int], _tick: int):
        overview = service.get_system_overview()
        badges, stats, warns, runs_tbl, sel_opts = render_overview_components(overview)

        counts = overview.get("counts", {})
        all_ok = overview.get("all_services_available", False)
        kpi_db = [
            html.Div("База даних Prozorro", className="kpi-label"),
            html.Div(f"{counts.get('tenders', 0)} тендерів • {counts.get('companies', 0)} компаній", className="kpi-value"),
            html.Div(
                dbc.Badge("Усі сервіси онлайн", color="success") if all_ok else dbc.Badge("Перевірте стан сервісів", color="warning"),
                className="kpi-sub",
            ),
        ]
        return badges, stats, warns, runs_tbl, sel_opts, kpi_db

    @app.callback(
        Output("data-action-status", "children"),
        Output("store-overview-tick", "data", allow_duplicate=True),
        Input("btn-collect-prozorro", "n_clicks"),
        Input("btn-recompute-features", "n_clicks"),
        State("input-collect-count", "value"),
        State("store-overview-tick", "data"),
        prevent_initial_call=True,
    )
    def handle_data_actions(
        _collect_clicks: Optional[int],
        _recompute_clicks: Optional[int],
        max_tenders: Optional[int],
        tick: int,
    ):
        trig = ctx.triggered_id
        try:
            if trig == "btn-collect-prozorro":
                res = service.collect_prozorro_sample_and_recompute(max_tenders=int(max_tenders or 15))
                coll = res["collected"]
                feat = res["features"]
                msg = (
                    f"Завантажено конкурентних торгів Prozorro: нових={coll.get('total_tenders_saved_new', 0)}, "
                    f"оновлено={coll.get('total_tenders_updated', 0)} "
                    f"(пропущено неконкурентних/незавершених={coll.get('total_tenders_skipped', 0)}); "
                    f"ознаки оновлено ({feat.get('companies_processed', 0)} компаній, {feat.get('pairs_processed', 0)} пар)."
                )
                return dbc.Alert(msg, color="success", className="py-2 mb-0 small"), (tick or 0) + 1
            if trig == "btn-recompute-features":
                feat = service.recompute_features(sync_to_neo4j=True)
                msg = f"Ознаки перераховано: компаній={feat.get('companies_processed', 0)}, пар={feat.get('pairs_processed', 0)}."
                return dbc.Alert(msg, color="success", className="py-2 mb-0 small"), (tick or 0) + 1
        except Exception as exc:
            return dbc.Alert(f"Помилка оновлення даних: {exc}", color="danger", className="py-2 mb-0 small"), no_update
        return no_update, no_update

    @app.callback(
        Output("store-current-run", "data"),
        Output("run-execution-banner", "children"),
        Output("kpi-run-card", "children"),
        Output("kpi-risks-card", "children"),
        Output("kpi-consensus-card", "children"),
        Output("store-overview-tick", "data", allow_duplicate=True),
        Input("btn-execute-analysis", "n_clicks"),
        Input("btn-load-saved-run", "n_clicks"),
        Input("btn-refresh-overview", "n_clicks"),
        State("run-source-dropdown", "value"),
        State("run-mode-dropdown", "value"),
        State("run-submode-dropdown", "value"),
        State("run-min-votes", "value"),
        State("run-threshold", "value"),
        State("run-seed", "value"),
        State("run-sensitivity-dropdown", "value"),
        State("saved-run-selector", "value"),
        State("store-overview-tick", "data"),
        State("store-current-run", "data"),
        prevent_initial_call="initial_duplicate",
    )
    def handle_run_or_load(
        _run_clicks: Optional[int],
        _load_clicks: Optional[int],
        _refresh_clicks: Optional[int],
        source: str,
        mode: str,
        sub_mode: str,
        min_votes: Optional[int],
        threshold: Optional[float],
        seed: Optional[int],
        sensitivity_preset: Optional[str],
        selected_run_id: Optional[int],
        tick: int,
        existing_payload: Optional[Dict[str, Any]],
    ):
        trig = ctx.triggered_id
        payload: Optional[Dict[str, Any]] = existing_payload
        banner: Any = no_update
        next_tick: Any = no_update

        if trig is None or trig == "btn-refresh-overview":
            if payload is None:
                overview = service.get_system_overview()
                runs = overview.get("runs_history") or []
                if runs:
                    payload = service.load_saved_run(runs[0]["id"])
                    if payload:
                        banner = dbc.Alert(
                            f"Автоматично завантажено останню перевірку з БД (Run #{payload.get('analysis_run_id')}).",
                            color="light",
                            className="py-2 mb-0 border small",
                        )
        elif trig == "btn-load-saved-run":
            if not selected_run_id:
                return no_update, dbc.Alert("Оберіть перевірку зі списку вище.", color="warning", className="py-2 small"), no_update, no_update, no_update, no_update
            payload = service.load_saved_run(int(selected_run_id))
            if not payload:
                return no_update, dbc.Alert("Перевірку не знайдено у БД.", color="danger", className="py-2 small"), no_update, no_update, no_update, no_update
            banner = dbc.Alert(f"Завантажено перевірку #{payload.get('analysis_run_id')} із PostgreSQL.", color="info", className="py-2 mb-0 small")
        elif trig == "btn-execute-analysis":
            try:
                detector = sub_mode if mode == "individual" else "isolation_forest"
                ens_method = sub_mode if mode == "static_ensemble" else "averaging"
                payload = service.execute_analysis(
                    source=source or "database",
                    mode=mode,  # type: ignore[arg-type]
                    detector=detector,  # type: ignore[arg-type]
                    ensemble_method=ens_method,  # type: ignore[arg-type]
                    min_votes=int(min_votes or 2),
                    anomaly_threshold=float(threshold or 0.35),
                    synthetic_seed=int(seed or 42),
                    sensitivity_preset=sensitivity_preset or "small_dataset",
                )
            except Exception as exc:
                return no_update, dbc.Alert(f"Помилка запуску: {exc}", color="danger", className="py-2 small"), no_update, no_update, no_update, no_update

            is_synth = payload.get("is_synthetic", False)
            banner = dbc.Alert(
                [
                    dbc.Badge("[SYNTHETIC BENCHMARK]" if is_synth else f"Збережено в БД (Run #{payload.get('analysis_run_id')})", color="warning" if is_synth else "success", className="me-2"),
                    f"Готово за {payload['runtime_seconds']} с. Перевірено сутностей: {payload['total_entities']}, виявлено потенційних ризиків: {payload['anomalies_detected']}.",
                ],
                color="success" if payload["status"] == "completed" else "info",
                className="py-2 mb-0 small",
            )
            if not is_synth:
                next_tick = (tick or 0) + 1

        if not payload:
            kpi_run = [
                html.Div("Поточний аналіз", className="kpi-label"),
                html.Div("Ще не запущено", className="kpi-value"),
                html.Div("Натисніть «▶ Запустити аналіз»", className="kpi-sub"),
            ]
            kpi_risks = [
                html.Div("Виявлені ризики", className="kpi-label"),
                html.Div("—", className="kpi-value"),
                html.Div("Очікування запуску", className="kpi-sub"),
            ]
            kpi_cons = [
                html.Div("Консенсус (переперевірки)", className="kpi-label"),
                html.Div("—", className="kpi-value"),
                html.Div("Повторні перевірки агентів", className="kpi-sub"),
            ]
            return payload, banner, kpi_run, kpi_risks, kpi_cons, next_tick

        is_synth = payload.get("is_synthetic", False)
        mode_ua = MODE_LABELS_UA.get(payload["mode"], payload["mode"])
        kpi_run = [
            html.Div("Поточний аналіз", className="kpi-label"),
            html.Div("Синтетичний стенд" if is_synth else f"База даних (Run #{payload.get('analysis_run_id')})", className="kpi-value"),
            html.Div(f"{mode_ua} • {payload.get('runtime_seconds')} с", className="kpi-sub"),
        ]
        kpi_risks = [
            html.Div("Потенційні ризики", className="kpi-label"),
            html.Div(f"{payload.get('anomalies_detected', 0)} з {payload.get('total_entities', 0)}", className="kpi-value"),
            html.Div(f"Статус перевірки: {payload.get('status')}", className="kpi-sub"),
        ]
        kpi_cons = [
            html.Div("Консенсус агентів", className="kpi-label"),
            html.Div(f"{payload.get('reverification_count', 0)} переперевірок", className="kpi-value"),
            html.Div(f"Збоїв агентів: {payload.get('failed_detectors_count', 0)}", className="kpi-sub"),
        ]
        return payload, banner, kpi_run, kpi_risks, kpi_cons, next_tick

    @app.callback(
        Output("entities-results-table", "data"),
        Output("entities-results-table", "selected_rows"),
        Output("feedback-entity-dropdown", "options"),
        Output("graph-focus-dropdown", "options"),
        Input("store-current-run", "data"),
        Input("filter-risk-level", "value"),
        Input("filter-status", "value"),
        Input("filter-min-score", "value"),
    )
    def filter_entities_table(
        run_payload: Optional[Dict[str, Any]],
        risk_levels: Optional[List[str]],
        statuses: Optional[List[str]],
        min_score: Optional[float],
    ):
        if not run_payload or not run_payload.get("entity_rows"):
            return [], [], [], []

        all_rows = list(run_payload["entity_rows"])
        allowed_risks = set(risk_levels or [])
        allowed_statuses = set(statuses or [])
        score_floor = float(min_score or 0.0)

        filtered = []
        for r in all_rows:
            if allowed_risks and r["risk_level"] not in allowed_risks:
                continue
            if allowed_statuses and r["status"] not in allowed_statuses:
                continue
            if float(r["score"]) < score_floor:
                continue
            agr = r.get("agreement_ratio")
            filtered.append(
                {
                    "entity_key": r["entity_key"],
                    "label": r["label"],
                    "entity_type_ua": "Компанія" if r["entity_type"] == "company" else "Пара компаній",
                    "score": r["score"],
                    "risk_level": r["risk_level"],
                    "risk_label_ua": RISK_LABELS_UA.get(r["risk_level"], r["risk_level"]),
                    "agreement_pct": f"{int(round(float(agr) * 100))}%" if agr is not None else "—",
                }
            )

        dropdown_opts = [
            {"label": f"{r['label']} — {RISK_LABELS_UA.get(r['risk_level'], r['risk_level'])} (бал {r['score']})", "value": r["entity_key"]}
            for r in all_rows
        ]
        selected = [0] if filtered else []
        return filtered, selected, dropdown_opts, dropdown_opts

    @app.callback(
        Output("entity-explanation-card", "children"),
        Output("entity-scores-chart", "figure"),
        Input("entities-results-table", "selected_rows"),
        Input("entities-results-table", "data"),
        State("store-current-run", "data"),
    )
    def update_entity_explainability(
        selected_rows: Optional[List[int]],
        table_data: Optional[List[Dict[str, Any]]],
        run_payload: Optional[Dict[str, Any]],
    ):
        if not table_data or not selected_rows or not run_payload:
            return render_entity_explanation(None), build_agent_scores_bar_figure({})

        idx = selected_rows[0]
        if idx < 0 or idx >= len(table_data):
            return render_entity_explanation(None), build_agent_scores_bar_figure({})

        ekey = table_data[idx]["entity_key"]
        full_row = next((r for r in run_payload.get("entity_rows", []) if r["entity_key"] == ekey), None)
        return render_entity_explanation(full_row), build_agent_scores_bar_figure(full_row or {})

    @app.callback(
        Output("feedback-result-banner", "children"),
        Output("store-reputation-tick", "data"),
        Input("btn-submit-feedback", "n_clicks"),
        State("feedback-entity-dropdown", "value"),
        State("feedback-decision-dropdown", "value"),
        State("feedback-type-dropdown", "value"),
        State("store-current-run", "data"),
        State("store-reputation-tick", "data"),
        prevent_initial_call=True,
    )
    def handle_expert_feedback(
        _n_clicks: Optional[int],
        entity_key: Optional[str],
        decision: Optional[str],
        anomaly_type: Optional[str],
        run_payload: Optional[Dict[str, Any]],
        rep_tick: int,
    ):
        if not entity_key:
            return dbc.Alert("Оберіть компанію або пару зі списку вище.", color="warning", className="py-2 small"), no_update

        res = service.submit_expert_feedback(
            entity_key_str=entity_key,
            decision=decision or "anomaly",
            anomaly_type=anomaly_type,
            current_run_payload=run_payload,
        )
        color = {"updated": "success", "no_changes": "warning"}.get(res["status"], "danger")
        return dbc.Alert(res["message"], color=color, className="py-2 mb-0 small"), (rep_tick or 0) + 1

    @app.callback(
        Output("agent-weights-chart", "figure"),
        Output("reputation-history-chart", "figure"),
        Output("consensus-events-table", "data"),
        Output("type-trust-table", "data"),
        Input("store-current-run", "data"),
        Input("store-reputation-tick", "data"),
    )
    def update_reputation_and_consensus_views(
        run_payload: Optional[Dict[str, Any]],
        _rep_tick: int,
    ):
        state = service.get_reputation_and_consensus_state(current_run_payload=run_payload)
        weights_fig = build_agent_weights_figure(state["trust_scores"], state["adaptive_weights"])
        hist_fig = build_reputation_history_figure(state["history_rows"])

        formatted_consensus = [
            {
                "entity_key": ev.get("entity_key", "—"),
                "round_number": ev.get("round_number"),
                "target_agents": ", ".join(AGENT_DISPLAY_NAMES.get(a, a) for a in (ev.get("target_agents") or [])),
                "initial_scores": _fmt_scores_inline(ev.get("initial_scores")),
                "reverified_scores": _fmt_scores_inline(ev.get("reverified_scores")),
                "resolved_status": "Переперевірено" if ev.get("resolved_status") == "reverified" else str(ev.get("resolved_status")),
                "trigger_reason": ev.get("trigger_reason"),
            }
            for ev in state["consensus_rows"]
        ]
        pretty_type_trusts = [
            {
                "agent_label": AGENT_DISPLAY_NAMES.get(row["agent_name"], row["agent_name"]),
                "anomaly_type": row["anomaly_type"],
                "trust_score": row["trust_score"],
            }
            for row in state["type_trust_scores"]
        ]
        return weights_fig, hist_fig, formatted_consensus, pretty_type_trusts

    @app.callback(
        Output("participants-cytoscape", "elements"),
        Output("participants-cytoscape", "layout"),
        Output("graph-backend-badge", "children"),
        Input("btn-refresh-graph", "n_clicks"),
        Input("store-current-run", "data"),
        Input("graph-focus-dropdown", "value"),
        Input("graph-layout-dropdown", "value"),
        Input("graph-show-isolated", "value"),
        State("run-seed", "value"),
    )
    def update_network_graph(
        _n_clicks: Optional[int],
        run_payload: Optional[Dict[str, Any]],
        focus_key: Optional[str],
        layout_name: Optional[str],
        show_isolated: Optional[bool],
        seed: Optional[int],
    ):
        source = "synthetic" if (run_payload and run_payload.get("is_synthetic")) else "database"
        graph_data = service.get_network_graph_elements(
            source=source,
            current_run_payload=run_payload,
            focus_entity_key=focus_key,
            synthetic_seed=int(seed or 42),
            show_isolated=bool(show_isolated),
        )
        src_ua = {"neo4j": "Neo4j (живий граф)", "postgresql_fallback": "PostgreSQL (резервний режим)", "synthetic": "Синтетичний стенд"}.get(
            graph_data["backend"], graph_data["backend"]
        )
        hidden_cnt = int(graph_data.get("isolated_hidden_count", 0))
        hidden_note = f" • приховано ізольованих: {hidden_cnt}" if hidden_cnt > 0 else ""
        badge_text = (
            f"Мережа зв'язків ({src_ua}) — показано компаній: {graph_data['nodes_count']}, "
            f"зв'язків: {graph_data['edges_count']}{hidden_note}"
        )
        chosen_layout = layout_name or "cose"
        layout_cfg: Dict[str, Any] = {"name": chosen_layout, "padding": 30}
        if chosen_layout == "cose":
            layout_cfg.update({"nodeRepulsion": 9000, "idealEdgeLength": 115, "animate": False})
        return graph_data["elements"], layout_cfg, badge_text

    @app.callback(
        Output("graph-selection-details", "children"),
        Input("participants-cytoscape", "tapNodeData"),
        Input("participants-cytoscape", "tapEdgeData"),
    )
    def show_graph_element_details(
        node_data: Optional[Dict[str, Any]],
        edge_data: Optional[Dict[str, Any]],
    ):
        trig = ctx.triggered_id
        if trig == "participants-cytoscape" and node_data:
            risk = str(node_data.get("risk_level", "low"))
            return html.Div(
                [
                    html.H6(node_data.get("full_label", node_data.get("label", ""))),
                    html.Div(f"ЄДРПОУ: {node_data.get('edrpou', '—')}"),
                    html.Div(f"Оцінка ризику: {RISK_LABELS_UA.get(risk, risk)} (бал {node_data.get('score', 0.0)})"),
                ]
            )
        if edge_data:
            return html.Div(
                [
                    html.H6(f"Тип зв'язку: {edge_data.get('edge_type', '')}"),
                    html.Div(f"Опис: {edge_data.get('label', '')}"),
                ]
            )
        return "Натисніть мишкою на будь-яку компанію чи лінію зв'язку на графі зліва."

    @app.callback(
        Output("store-comparison-data", "data"),
        Output("comparison-limitations-box", "children"),
        Output("comparison-metrics-chart", "figure"),
        Output("comparison-runtime-chart", "figure"),
        Output("comparison-results-table", "data"),
        Input("btn-run-comparison", "n_clicks"),
        State("compare-source-dropdown", "value"),
        State("compare-seed-input", "value"),
        prevent_initial_call=True,
    )
    def handle_experiment_comparison(
        _n_clicks: Optional[int],
        source: Optional[str],
        seed: Optional[int],
    ):
        comp_res = service.run_comparison(
            source=source or "database",
            synthetic_seed=int(seed or 42),
        )
        rep = comp_res["report"]
        approaches = rep.get("approaches", [])
        has_gt = bool(rep.get("has_ground_truth"))

        alerts = [
            dbc.Alert(
                [
                    html.Strong("Висновок порівняння: "),
                    comp_res.get("summary_conclusion", ""),
                ],
                color="success" if has_gt else "primary",
                className="py-2 mb-2",
            ),
            dbc.Alert(comp_res["note"], color="light", className="py-2 mb-2 border small"),
        ]
        if rep.get("limitations"):
            alerts.append(
                dbc.Alert(
                    [html.Strong("Обмеження: "), " ".join(rep["limitations"])],
                    color="secondary",
                    className="py-2 mb-0 small",
                )
            )

        metrics_fig = build_comparison_metrics_figure(approaches, has_ground_truth=has_gt)
        runtime_fig = build_comparison_runtime_figure(approaches)

        table_rows = [
            {
                "approach_label": a["approach_label"],
                "mode": MODE_LABELS_UA.get(a["mode"], a["mode"]),
                "precision": a["precision"] if a["precision"] is not None else "Немає розмітки",
                "recall": a["recall"] if a["recall"] is not None else "—",
                "f1_score": a["f1_score"] if a["f1_score"] is not None else "—",
                "pr_auc": a["pr_auc"] if a["pr_auc"] is not None else "—",
                "false_positives": a["false_positives"] if a["false_positives"] is not None else "—",
                "false_negatives": a["false_negatives"] if a["false_negatives"] is not None else "—",
                "anomalies_detected": a["anomalies_detected"],
                "reverification_count": a["reverification_count"],
                "runtime_seconds": a["runtime_seconds"],
                "notes": a["notes"],
            }
            for a in approaches
        ]
        return comp_res, html.Div(alerts), metrics_fig, runtime_fig, table_rows
