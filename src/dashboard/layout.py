"""Модульний, дружній до користувача інтерфейс Plotly Dash для Prozorro Anomaly Monitor (Етап 10)."""

from dash import dash_table, dcc, html
import dash_bootstrap_components as dbc
import dash_cytoscape as cyto

CYTOSCAPE_STYLESHEET = [
    {
        "selector": "node",
        "style": {
            "label": "data(label)",
            "font-size": "6.5px",
            "font-weight": 500,
            "text-valign": "bottom",
            "text-halign": "center",
            "text-margin-y": 4,
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.85,
            "text-background-padding": "1.5px",
            "text-background-shape": "roundrectangle",
            "text-wrap": "ellipsis",
            "text-max-width": "64px",
            "color": "#1e293b",
            "background-color": "#2563eb",
            "width": "data(node_size)",
            "height": "data(node_size)",
            "border-width": 1.8,
            "border-color": "#ffffff",
        },
    },
    {
        "selector": "edge",
        "style": {
            "width": "data(edge_width)",
            "curve-style": "bezier",
            "target-arrow-shape": "none",
            "opacity": 0.85,
            "font-size": "6px",
            "label": "data(short_label)",
            "text-rotation": "autorotate",
            "text-margin-y": -7,
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.88,
            "text-background-padding": "1.5px",
            "text-background-shape": "roundrectangle",
            "color": "#475569",
            "line-color": "#94a3b8",
        },
    },
    {"selector": "node.risk-high", "style": {"background-color": "#dc2626"}},
    {"selector": "node.risk-medium", "style": {"background-color": "#f59e0b"}},
    {"selector": "node.risk-low", "style": {"background-color": "#16a34a"}},
    {"selector": "node.risk-insufficient_data", "style": {"background-color": "#94a3b8"}},
    {"selector": "edge.risk-high", "style": {"line-color": "#dc2626", "opacity": 0.95}},
    {"selector": "edge.risk-medium", "style": {"line-color": "#f59e0b", "opacity": 0.9}},
    {"selector": "edge.risk-low", "style": {"line-color": "#94a3b8"}},
    {"selector": "edge.risk-insufficient_data", "style": {"line-color": "#cbd5e1"}},
    {
        "selector": ".edge-affiliation",
        "style": {
            "line-style": "dashed",
            "line-color": "#7c3aed",
        },
    },
    {
        "selector": ".edge-same-contact",
        "style": {
            "line-style": "dashed",
            "line-color": "#dc2626",
            "width": 2.8,
        },
    },
    {
        "selector": "node:selected",
        "style": {
            "border-color": "#0f172a",
            "border-width": 3,
            "font-size": "8.5px",
            "font-weight": 700,
            "text-max-width": "120px",
            "z-index": 999,
        },
    },
    {
        "selector": "edge:selected",
        "style": {
            "opacity": 1.0,
            "font-size": "8px",
            "font-weight": 700,
            "z-index": 999,
        },
    },
]


def _build_kpi_strip() -> dbc.Row:
    return dbc.Row(
        [
            dbc.Col(html.Div(id="kpi-db-card", className="kpi-card"), md=3, sm=6, className="mb-3"),
            dbc.Col(html.Div(id="kpi-run-card", className="kpi-card"), md=3, sm=6, className="mb-3"),
            dbc.Col(html.Div(id="kpi-risks-card", className="kpi-card"), md=3, sm=6, className="mb-3"),
            dbc.Col(html.Div(id="kpi-consensus-card", className="kpi-card"), md=3, sm=6, className="mb-3"),
        ]
    )


def _build_overview_and_runner_tab() -> dbc.Tab:
    return dbc.Tab(
        label="1. Старт та запуск аналізу",
        tab_id="tab-overview",
        children=html.Div(
            className="pt-3",
            children=[
                html.Div(
                    [
                        html.Strong("Як почати роботу (3 прості кроки): "),
                        "1) Оберіть джерело даних (реальна база або демонстраційний стенд) та метод нижче. ",
                        "2) Натисніть «▶ Запустити аналіз». ",
                        "3) Перейдіть у вкладку «2. Аномалії та пояснення», щоб побачити причини ризику по кожній компанії.",
                    ],
                    className="guide-banner",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Запуск пошуку аномалій"),
                                    dbc.CardBody(
                                        [
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Звідки брати дані?"),
                                                            dcc.Dropdown(
                                                                id="run-source-dropdown",
                                                                options=[
                                                                    {
                                                                        "label": "Реальна база Prozorro (PostgreSQL)",
                                                                        "value": "database",
                                                                    },
                                                                    {
                                                                        "label": "Демонстраційний стенд [SYNTHETIC BENCHMARK]",
                                                                        "value": "synthetic",
                                                                    },
                                                                ],
                                                                value="database",
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        md=6,
                                                        className="mb-3",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Як аналізувати?"),
                                                            dcc.Dropdown(
                                                                id="run-mode-dropdown",
                                                                options=[
                                                                    {
                                                                        "label": "Мультиагентна система Mesa (Рекомендовано)",
                                                                        "value": "adaptive_mesa",
                                                                    },
                                                                    {
                                                                        "label": "Статичний ансамбль (без адаптації)",
                                                                        "value": "static_ensemble",
                                                                    },
                                                                    {
                                                                        "label": "Один окремий алгоритм",
                                                                        "value": "individual",
                                                                    },
                                                                ],
                                                                value="adaptive_mesa",
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        md=6,
                                                        className="mb-3",
                                                    ),
                                                ]
                                            ),
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        id="col-submode",
                                                        children=[
                                                            dbc.Label("Який алгоритм / правило об'єднання"),
                                                            dcc.Dropdown(
                                                                id="run-submode-dropdown",
                                                                options=[
                                                                    {"label": "Консенсус і довіра агентів (Mesa)", "value": "adaptive_consensus"},
                                                                ],
                                                                value="adaptive_consensus",
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        md=4,
                                                        className="mb-3",
                                                    ),
                                                    dbc.Col(
                                                        id="col-min-votes",
                                                        children=[
                                                            dbc.Label("Мін. голосів детекторів (1–3)"),
                                                            dbc.Input(id="run-min-votes", type="number", min=1, max=3, step=1, value=2),
                                                        ],
                                                        md=4,
                                                        className="mb-3",
                                                    ),
                                                    dbc.Col(
                                                        id="col-threshold",
                                                        children=[
                                                            dbc.Label("Поріг ризику Averaging (0–1)"),
                                                            dbc.Input(
                                                                id="run-threshold",
                                                                type="number",
                                                                min=0.05,
                                                                max=0.95,
                                                                step=0.05,
                                                                value=0.35,
                                                            ),
                                                        ],
                                                        md=4,
                                                        className="mb-3",
                                                    ),
                                                    dbc.Col(
                                                        id="col-seed",
                                                        children=[
                                                            dbc.Label("Код генерації стенду (Seed)"),
                                                            dbc.Input(id="run-seed", type="number", min=1, step=1, value=42),
                                                        ],
                                                        md=4,
                                                        className="mb-3",
                                                    ),
                                                ]
                                            ),
                                            dbc.Button(
                                                "▶ Запустити аналіз",
                                                id="btn-execute-analysis",
                                                color="primary",
                                                size="lg",
                                                className="w-100 fw-semibold",
                                            ),
                                            dcc.Loading(html.Div(id="run-execution-banner", className="mt-3")),
                                        ]
                                    ),
                                ],
                                className="mb-3 section-card",
                            ),
                            md=7,
                        ),
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Дані та сервіси бази"),
                                    dbc.CardBody(
                                        [
                                            html.Div(id="health-services-container", className="mb-2"),
                                            html.Div(id="dataset-stats-container", className="mb-2"),
                                            html.Div(id="dataset-warning-container", className="mb-3"),
                                            html.Hr(),
                                            html.Strong("Поповнення конкурентних торгів Prozorro", className="small"),
                                            html.P(
                                                "Завжди завантажуються лише завершені конкурентні торги (open/selective) зі ставками, після чого автоматично оновлюються ознаки та граф.",
                                                className="text-muted small mb-2",
                                            ),
                                            dbc.InputGroup(
                                                [
                                                    dbc.InputGroupText("Торгів:"),
                                                    dbc.Input(
                                                        id="input-collect-count",
                                                        type="number",
                                                        min=1,
                                                        max=100,
                                                        step=1,
                                                        value=15,
                                                    ),
                                                    dbc.Button(
                                                        "⬇ Завантажити конкурентні торги",
                                                        id="btn-collect-prozorro",
                                                        color="outline-primary",
                                                    ),
                                                ],
                                                className="mb-2",
                                            ),
                                            dbc.Button(
                                                "↻ Перерахувати ознаки з наявної БД",
                                                id="btn-recompute-features",
                                                color="outline-secondary",
                                                size="sm",
                                                className="w-100",
                                            ),
                                            dcc.Loading(html.Div(id="data-action-status", className="mt-2")),
                                        ]
                                    ),
                                ],
                                className="mb-3 section-card",
                            ),
                            md=5,
                        ),
                    ]
                ),
                dbc.Card(
                    [
                        dbc.CardHeader("Попередні збережені перевірки (Історія запусків)"),
                        dbc.CardBody(
                            [
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="saved-run-selector",
                                                placeholder="Оберіть минулу перевірку для відкриття...",
                                            ),
                                            md=9,
                                        ),
                                        dbc.Col(
                                            dbc.Button(
                                                "Відкрити обрану перевірку",
                                                id="btn-load-saved-run",
                                                color="secondary",
                                                className="w-100",
                                            ),
                                            md=3,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                dash_table.DataTable(
                                    id="saved-runs-table",
                                    columns=[
                                        {"name": "№", "id": "id"},
                                        {"name": "Режим", "id": "execution_mode"},
                                        {"name": "Деталі методу", "id": "sub_mode"},
                                        {"name": "Статус", "id": "status"},
                                        {"name": "Перевірено", "id": "total_entities_analyzed"},
                                        {"name": "Ризиків", "id": "total_anomalies_detected"},
                                        {"name": "Переперевірок", "id": "reverification_count"},
                                        {"name": "Збоїв", "id": "failed_agents_count"},
                                        {"name": "Час (с)", "id": "runtime_seconds"},
                                        {"name": "Коли запущено", "id": "started_at"},
                                    ],
                                    data=[],
                                    page_size=6,
                                    style_table={"overflowX": "auto"},
                                    style_cell={"textAlign": "left", "fontSize": "13px", "padding": "7px"},
                                ),
                            ]
                        ),
                    ],
                    className="section-card",
                ),
            ],
        ),
    )


def _build_anomalies_explainability_tab() -> dbc.Tab:
    return dbc.Tab(
        label="2. Аномалії та пояснення",
        tab_id="tab-anomalies",
        children=html.Div(
            className="pt-3",
            children=[
                html.Div(
                    [
                        html.Strong("Що тут відбувається: "),
                        "У таблиці зліва перелічені всі перевірені компанії та пари компаній. "
                        "Натисніть на будь-який рядок, щоб праворуч побачити зрозуміле пояснення — які саме агенти виявили відхилення і чому.",
                    ],
                    className="guide-banner",
                ),
                dbc.Card(
                    [
                        dbc.CardBody(
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            dbc.Label("Пошук компанії або ЄДРПОУ"),
                                            dbc.Input(
                                                id="filter-search-query",
                                                type="text",
                                                placeholder="Введіть назву компанії або ЄДРПОУ...",
                                                value="",
                                            ),
                                        ],
                                        md=4,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Label("Фільтр за рівнем ризику"),
                                            dcc.Dropdown(
                                                id="filter-risk-level",
                                                options=[
                                                    {"label": "Високий ризик", "value": "high"},
                                                    {"label": "Середній ризик", "value": "medium"},
                                                    {"label": "Низький ризик (норма)", "value": "low"},
                                                    {"label": "Мало даних (insufficient_data)", "value": "insufficient_data"},
                                                ],
                                                value=["high", "medium", "low", "insufficient_data"],
                                                multi=True,
                                            ),
                                        ],
                                        md=4,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Label("Статус перевірки"),
                                            dcc.Dropdown(
                                                id="filter-status",
                                                options=[
                                                    {"label": "Успішно перевірено (success)", "value": "success"},
                                                    {"label": "Мало даних (insufficient_data)", "value": "insufficient_data"},
                                                    {"label": "Помилка (error)", "value": "error"},
                                                ],
                                                value=["success", "insufficient_data", "error"],
                                                multi=True,
                                            ),
                                        ],
                                        md=2,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Label("Мін. бал (0–1)"),
                                            dbc.Input(
                                                id="filter-min-score",
                                                type="number",
                                                min=0.0,
                                                max=1.0,
                                                step=0.05,
                                                value=0.0,
                                            ),
                                        ],
                                        md=2,
                                    ),
                                ]
                            )
                        )
                    ],
                    className="mb-3 section-card",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Перевірені компанії та пари (натисніть на рядок для деталей)"),
                                    dbc.CardBody(
                                        dash_table.DataTable(
                                            id="entities-results-table",
                                            columns=[
                                                {"name": "Компанія або пара", "id": "label"},
                                                {"name": "Тип", "id": "entity_type_ua"},
                                                {"name": "Бал ризику", "id": "score"},
                                                {"name": "Висновок", "id": "risk_label_ua"},
                                                {"name": "Згода агентів", "id": "agreement_pct"},
                                            ],
                                            hidden_columns=["entity_key"],
                                            data=[],
                                            row_selectable="single",
                                            selected_rows=[],
                                            sort_action="native",
                                            page_size=12,
                                            style_table={"overflowX": "auto"},
                                            style_cell={
                                                "textAlign": "left",
                                                "fontSize": "13px",
                                                "padding": "7px",
                                                "whiteSpace": "normal",
                                                "height": "auto",
                                            },
                                            style_data_conditional=[
                                                {
                                                    "if": {"filter_query": '{risk_level} = "high"'},
                                                    "backgroundColor": "#fee2e2",
                                                    "color": "#991b1b",
                                                },
                                                {
                                                    "if": {"filter_query": '{risk_level} = "medium"'},
                                                    "backgroundColor": "#fef3c7",
                                                    "color": "#92400e",
                                                },
                                                {
                                                    "if": {"filter_query": '{risk_level} = "insufficient_data"'},
                                                    "backgroundColor": "#f1f5f9",
                                                    "color": "#475569",
                                                },
                                            ],
                                        )
                                    ),
                                ],
                                className="section-card",
                            ),
                            md=5,
                        ),
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Пояснення, реальні закупівлі Prozorro та оцінки агентів"),
                                    dbc.CardBody(
                                        [
                                            dcc.Loading(html.Div(id="entity-explanation-card")),
                                            html.Div(
                                                className="mt-2",
                                                children=dcc.Graph(id="entity-scores-chart", config={"displayModeBar": False}),
                                            ),
                                        ]
                                    ),
                                ],
                                className="section-card",
                            ),
                            md=7,
                        ),
                    ]
                ),
            ],
        ),
    )


def _build_reputation_and_consensus_tab() -> dbc.Tab:
    return dbc.Tab(
        label="3. Довіра агентів, консенсус та фідбек",
        tab_id="tab-reputation",
        children=html.Div(
            className="pt-3",
            children=[
                html.Div(
                    [
                        html.Strong("Навіщо ця вкладка: "),
                        "Тут ви можете навчити систему: вкажіть для будь-якої компанії, чи справді там є аномалія. "
                        "Агенти, які вгадали правильно, отримають вищу вагу (trust_score), а ті, що помилилися — нижчу.",
                    ],
                    className="guide-banner",
                ),
                dbc.Card(
                    [
                        dbc.CardHeader("Подати оцінку експерта (Ground Truth Feedback)"),
                        dbc.CardBody(
                            [
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            [
                                                dbc.Label("1. Оберіть компанію або пару"),
                                                dcc.Dropdown(
                                                    id="feedback-entity-dropdown",
                                                    placeholder="Спочатку запустіть аналіз на Вкладці 1...",
                                                ),
                                            ],
                                            md=4,
                                        ),
                                        dbc.Col(
                                            [
                                                dbc.Label("2. Ваш експертний вердикт"),
                                                dcc.Dropdown(
                                                    id="feedback-decision-dropdown",
                                                    options=[
                                                        {"label": "✔ Підтверджую: це аномалія / ризик", "value": "anomaly"},
                                                        {"label": "✖ Помилкове спрацювання: це норма", "value": "normal"},
                                                    ],
                                                    value="anomaly",
                                                    clearable=False,
                                                ),
                                            ],
                                            md=4,
                                        ),
                                        dbc.Col(
                                            [
                                                dbc.Label("3. Характер індикатора (опційно)"),
                                                dcc.Dropdown(
                                                    id="feedback-type-dropdown",
                                                    options=[
                                                        {"label": "Можлива змова / координація (collusion)", "value": "collusion"},
                                                        {"label": "Нетипова поведінка на торгах (behavioral)", "value": "behavioral"},
                                                        {"label": "Статистичне відхилення (statistical)", "value": "statistical"},
                                                        {"label": "Багатовимірна ML-аномалія (ml_outlier)", "value": "ml_outlier"},
                                                        {"label": "Типова поведінка (normal)", "value": "normal"},
                                                    ],
                                                    placeholder="Автоматично / без уточнення",
                                                ),
                                            ],
                                            md=4,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                dbc.Button(
                                    "Зберегти оцінку та оновити ваги агентів",
                                    id="btn-submit-feedback",
                                    color="success",
                                ),
                                html.Div(id="feedback-result-banner", className="mt-3"),
                            ]
                        ),
                    ],
                    className="mb-3 section-card",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(dbc.CardBody(dcc.Graph(id="agent-weights-chart", config={"displayModeBar": False})), className="mb-3 section-card"),
                            md=6,
                        ),
                        dbc.Col(
                            dbc.Card(dbc.CardBody(dcc.Graph(id="reputation-history-chart", config={"displayModeBar": False})), className="mb-3 section-card"),
                            md=6,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Коли агенти сперечались: події повторної перевірки (Консенсус)"),
                                    dbc.CardBody(
                                        dash_table.DataTable(
                                            id="consensus-events-table",
                                            columns=[
                                                {"name": "Об'єкт", "id": "entity_key"},
                                                {"name": "Раунд", "id": "round_number"},
                                                {"name": "Хто переперевіряв", "id": "target_agents"},
                                                {"name": "Оцінки ДО", "id": "initial_scores"},
                                                {"name": "Оцінки ПІСЛЯ", "id": "reverified_scores"},
                                                {"name": "Результат", "id": "resolved_status"},
                                                {"name": "Причина суперечки", "id": "trigger_reason"},
                                            ],
                                            data=[],
                                            page_size=6,
                                            style_table={"overflowX": "auto"},
                                            style_cell={"textAlign": "left", "fontSize": "12px", "padding": "7px", "whiteSpace": "normal"},
                                        )
                                    ),
                                ],
                                className="mb-3 section-card",
                            ),
                            md=8,
                        ),
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Довіра за типами аномалій"),
                                    dbc.CardBody(
                                        dash_table.DataTable(
                                            id="type-trust-table",
                                            columns=[
                                                {"name": "Агент", "id": "agent_label"},
                                                {"name": "Тип аномалії", "id": "anomaly_type"},
                                                {"name": "Довіра", "id": "trust_score"},
                                            ],
                                            data=[],
                                            page_size=8,
                                            style_cell={"textAlign": "left", "fontSize": "12px", "padding": "7px"},
                                        )
                                    ),
                                ],
                                className="mb-3 section-card",
                            ),
                            md=4,
                        ),
                    ]
                ),
            ],
        ),
    )


def _build_graph_tab() -> dbc.Tab:
    return dbc.Tab(
        label="4. Карта зв'язків учасників",
        tab_id="tab-graph",
        children=html.Div(
            className="pt-3",
            children=[
                html.Div(
                    [
                        html.Strong("Що показує карта зв'язків: "),
                        "Кожен кружок — це компанія (червоний колір означає високий ризик). "
                        "Лінії показують спільну участь у закупівлях, пунктир — спільну адресу або керівника з бази Neo4j.",
                    ],
                    className="guide-banner",
                ),
                dbc.Card(
                    [
                        dbc.CardBody(
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            dbc.Label("Розташування вузлів"),
                                            dcc.Dropdown(
                                                id="graph-layout-dropdown",
                                                options=[
                                                    {"label": "Автоматичні кластери (Рекомендовано)", "value": "cose"},
                                                    {"label": "По колу", "value": "circle"},
                                                    {"label": "Ієрархічне дерево", "value": "breadthfirst"},
                                                    {"label": "Рівномірна сітка", "value": "grid"},
                                                ],
                                                value="cose",
                                                clearable=False,
                                            ),
                                        ],
                                        md=4,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Label("Показати зв'язки конкретної компанії"),
                                            dcc.Dropdown(
                                                id="graph-focus-dropdown",
                                                placeholder="Усі зв'язані кластери (або оберіть компанію)...",
                                            ),
                                        ],
                                        md=5,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Switch(
                                                id="graph-show-isolated",
                                                label="Показати ізольовані компанії",
                                                value=False,
                                                className="mt-2 small",
                                            ),
                                            dbc.Button(
                                                "↻ Оновити граф",
                                                id="btn-refresh-graph",
                                                color="primary",
                                                size="sm",
                                                className="w-100 mt-1",
                                            ),
                                        ],
                                        md=3,
                                    ),
                                ]
                            )
                        )
                    ],
                    className="mb-3 section-card",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader(html.Span(id="graph-backend-badge", children="Граф зв'язків")),
                                    dbc.CardBody(
                                        cyto.Cytoscape(
                                            id="participants-cytoscape",
                                            elements=[],
                                            layout={"name": "cose"},
                                            style={
                                                "width": "100%",
                                                "height": "680px",
                                                "backgroundColor": "#f8fafc",
                                                "border": "1px solid #e2e8f0",
                                                "borderRadius": "8px",
                                            },
                                            minZoom=0.25,
                                            maxZoom=3.0,
                                            stylesheet=CYTOSCAPE_STYLESHEET,
                                        ),
                                        className="p-2",
                                    ),
                                ],
                                className="section-card",
                            ),
                            md=9,
                        ),
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader("Інформація про вибраний елемент"),
                                    dbc.CardBody(
                                        [
                                            html.Div(
                                                id="graph-selection-details",
                                                children="Натисніть мишкою на будь-яку компанію чи лінію зв'язку на графі зліва.",
                                            ),
                                            html.Hr(),
                                            html.Div("Легенда карти", className="fw-semibold small mb-1"),
                                            html.Ul(
                                                [
                                                    html.Li("Червоний вузол — високий ризик компанії"),
                                                    html.Li("Помаранчевий вузол — середній ризик компанії"),
                                                    html.Li("Зелений вузол — типовий учасник"),
                                                    html.Li("Червона / помаранчева суцільна лінія — підозріла пара на торгах"),
                                                    html.Li("Сіра суцільна лінія — звичайна спільна участь"),
                                                    html.Li("Червоний пунктир — спільний телефон / email"),
                                                    html.Li("Фіолетовий пунктир — спільна адреса або контактна особа"),
                                                ],
                                                className="small text-muted mb-0",
                                            ),
                                        ]
                                    ),
                                ],
                                className="section-card",
                            ),
                            md=3,
                        ),
                    ]
                ),
            ],
        ),
    )


def _build_comparison_tab() -> dbc.Tab:
    return dbc.Tab(
        label="5. Порівняння всіх 6 методів",
        tab_id="tab-comparison",
        children=html.Div(
            className="pt-3",
            children=[
                html.Div(
                    [
                        html.Strong("Експериментальне порівняння підходів: "),
                        "На реальній БД без еталонної розмітки показується лише технічна активність та обмеження. "
                        "Для оцінки Precision / Recall / F1 / PR-AUC оберіть ізольований стенд [SYNTHETIC BENCHMARK].",
                    ],
                    className="guide-banner",
                ),
                dbc.Card(
                    [
                        dbc.CardBody(
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            dbc.Label("На яких даних порівнювати"),
                                            dcc.Dropdown(
                                                id="compare-source-dropdown",
                                                options=[
                                                    {"label": "Реальна база Prozorro (технічний звіт без розмітки)", "value": "database"},
                                                    {"label": "Стенд [SYNTHETIC BENCHMARK] (з еталонними мітками train/val/test)", "value": "synthetic"},
                                                ],
                                                value="database",
                                                clearable=False,
                                            ),
                                        ],
                                        md=6,
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Label("Seed для синтетичного стенду"),
                                            dbc.Input(id="compare-seed-input", type="number", min=1, step=1, value=42),
                                        ],
                                        md=3,
                                    ),
                                    dbc.Col(
                                        dbc.Button(
                                            "📊 Порівняти всі 6 підходів",
                                            id="btn-run-comparison",
                                            color="primary",
                                            className="w-100 mt-4",
                                        ),
                                        md=3,
                                    ),
                                ]
                            )
                        )
                    ],
                    className="mb-3 section-card",
                ),
                dcc.Loading(html.Div(id="comparison-limitations-box", className="mb-3")),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Card(dbc.CardBody(dcc.Graph(id="comparison-metrics-chart", config={"displayModeBar": False})), className="mb-3 section-card"),
                            md=7,
                        ),
                        dbc.Col(
                            dbc.Card(dbc.CardBody(dcc.Graph(id="comparison-runtime-chart", config={"displayModeBar": False})), className="mb-3 section-card"),
                            md=5,
                        ),
                    ]
                ),
                dbc.Card(
                    [
                        dbc.CardHeader("Зведена таблиця порівняння"),
                        dbc.CardBody(
                            dash_table.DataTable(
                                id="comparison-results-table",
                                columns=[
                                    {"name": "Метод", "id": "approach_label"},
                                    {"name": "Режим", "id": "mode"},
                                    {"name": "Precision", "id": "precision"},
                                    {"name": "Recall", "id": "recall"},
                                    {"name": "F1", "id": "f1_score"},
                                    {"name": "PR-AUC", "id": "pr_auc"},
                                    {"name": "Хибні (FP)", "id": "false_positives"},
                                    {"name": "Пропуски (FN)", "id": "false_negatives"},
                                    {"name": "Виявлено", "id": "anomalies_detected"},
                                    {"name": "Переперевірок", "id": "reverification_count"},
                                    {"name": "Час (с)", "id": "runtime_seconds"},
                                    {"name": "Примітка", "id": "notes"},
                                ],
                                data=[],
                                style_table={"overflowX": "auto"},
                                style_cell={"textAlign": "left", "fontSize": "12px", "padding": "7px", "whiteSpace": "normal"},
                            )
                        ),
                    ],
                    className="section-card mb-3",
                ),
                html.Div(id="comparison-mesa-rationale-box"),
            ],
        ),
    )


def create_dashboard_layout() -> html.Div:
    """Формує кореневий layout Dash-додатка."""
    return html.Div(
        className="dashboard-shell",
        children=[
            dcc.Store(id="store-current-run", data=None),
            dcc.Store(id="store-comparison-data", data=None),
            dcc.Store(id="store-reputation-tick", data=0),
            dcc.Store(id="store-overview-tick", data=0),
            html.Div(
                className="hero-header",
                children=[
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    html.H3("Інтелектуальний моніторинг закупівель Prozorro"),
                                    html.P(
                                        "Система поєднує поведінкові правила, машинне навчання, статистику та графовий аналіз (Mesa 3.5.4). "
                                        "Усі знахідки є індикаторами ризику для перевірки експертом, а не встановленням порушення.",
                                        className="hero-subtitle",
                                    ),
                                ],
                                md=9,
                            ),
                            dbc.Col(
                                dbc.Button(
                                    "↻ Оновити стан БД",
                                    id="btn-refresh-overview",
                                    color="light",
                                    outline=True,
                                    className="float-end mt-2",
                                ),
                                md=3,
                            ),
                        ]
                    ),
                ],
            ),
            _build_kpi_strip(),
            dbc.Tabs(
                id="dashboard-main-tabs",
                active_tab="tab-overview",
                children=[
                    _build_overview_and_runner_tab(),
                    _build_anomalies_explainability_tab(),
                    _build_reputation_and_consensus_tab(),
                    _build_graph_tab(),
                    _build_comparison_tab(),
                ],
            ),
        ],
    )
