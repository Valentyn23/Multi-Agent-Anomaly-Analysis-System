"""Побудова графіків Plotly для локального вебдашборду (Етап 10)."""

from typing import Any, Dict, List

import plotly.graph_objects as go


def _empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": "#6c757d"},
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=320,
        margin={"l": 30, "r": 20, "t": 50, "b": 30},
    )
    return fig


AGENT_DISPLAY_NAMES: Dict[str, str] = {
    "behavioral_agent": "Поведінковий (правила)",
    "isolation_forest_agent": "ML: Isolation Forest",
    "statistical_agent": "Статистичний (Z-score)",
    "graph_agent": "Графовий (зв'язки)",
    "fusion_agent": "Координатор (Fusion)",
    "isolation_forest": "ML: Isolation Forest",
    "graph_detector": "Графовий детектор",
    "one_class_svm": "ML: One-Class SVM",
}


def _pretty_agent(name: str) -> str:
    return AGENT_DISPLAY_NAMES.get(name, name)


def build_agent_scores_bar_figure(entity_row: Dict[str, Any]) -> go.Figure:
    """Порівняльний стовпчиковий графік оцінок агентів/детекторів для вибраної сутності."""
    if not entity_row:
        return _empty_figure(
            "Оцінки агентів по об'єкту",
            "Оберіть компанію або пару в таблиці ліворуч.",
        )

    norm_scores: Dict[str, float] = entity_row.get("normalized_scores") or {}
    if not norm_scores:
        return _empty_figure(
            f"Оцінки: {entity_row.get('label', '')}",
            "Недостатньо даних для побудови числових оцінок.",
        )

    agents = list(norm_scores.keys())
    pretty_names = [_pretty_agent(a) for a in agents]
    values = [float(norm_scores[a]) for a in agents]
    eff_weights: Dict[str, float] = entity_row.get("effective_weights") or {}
    colors = ["#dc2626" if v >= 0.65 else ("#d97706" if v >= 0.35 else "#16a34a") for v in values]

    text_labels = [
        f"{v:.2f}" + (f" (вага {eff_weights[a]:.2f})" if a in eff_weights else "")
        for a, v in zip(agents, values)
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=pretty_names,
                y=values,
                marker_color=colors,
                text=text_labels,
                textposition="auto",
            )
        ]
    )
    fig.add_hline(y=0.35, line_dash="dot", line_color="#d97706", annotation_text="Середній ризик (0.35)")
    fig.add_hline(y=0.65, line_dash="dash", line_color="#dc2626", annotation_text="Високий ризик (0.65)")
    fig.update_layout(
        title=f"Внесок кожного агента у фінальну оцінку",
        template="plotly_white",
        yaxis={"range": [0, 1.12], "title": "Нормалізований бал [0..1]"},
        xaxis={"title": ""},
        height=290,
        margin={"l": 45, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_agent_weights_figure(
    trust_scores: Dict[str, float],
    adaptive_weights: Dict[str, float],
) -> go.Figure:
    """Відображає поточні `trust_score` та адаптивні ваги агентів."""
    if not trust_scores and not adaptive_weights:
        return _empty_figure(
            "Рівень довіри та ваги агентів",
            "Дані репутації поки відсутні.",
        )

    agents = sorted(set(trust_scores.keys()) | set(adaptive_weights.keys()))
    pretty_names = [_pretty_agent(a) for a in agents]
    trust_vals = [float(trust_scores.get(a, 0.5)) for a in agents]
    weight_vals = [float(adaptive_weights.get(a, 0.25)) for a in agents]

    fig = go.Figure(
        data=[
            go.Bar(name="Рівень довіри (trust_score)", x=pretty_names, y=trust_vals, marker_color="#2563eb"),
            go.Bar(name="Вага голосу у рішенні", x=pretty_names, y=weight_vals, marker_color="#10b981"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Поточна довіра та вага кожного агента",
        template="plotly_white",
        yaxis={"range": [0, 1.1], "title": "Значення"},
        height=320,
        margin={"l": 45, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def build_reputation_history_figure(history_rows: List[Dict[str, Any]]) -> go.Figure:
    """Графік історії змін `trust_score` із таблиці `agent_reputation_history`."""
    if not history_rows:
        return _empty_figure(
            "Як змінювалась довіра після оцінок експерта",
            "Змін репутації ще немає — подайте першу експертну оцінку вище.",
        )

    by_agent: Dict[str, List[Dict[str, Any]]] = {}
    for row in history_rows:
        by_agent.setdefault(str(row.get("agent_name", "unknown")), []).append(row)

    fig = go.Figure()
    for agent_name, rows in sorted(by_agent.items()):
        x_vals = [f"Крок {idx + 1}" for idx in range(len(rows))]
        y_vals = [float(r.get("new_trust_score", 0.5)) for r in rows]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=_pretty_agent(agent_name),
            )
        )

    fig.update_layout(
        title="Динаміка довіри агентів за кроками",
        template="plotly_white",
        yaxis={"range": [0.0, 1.05], "title": "trust_score"},
        xaxis={"title": "Етап зворотного зв'язку"},
        height=320,
        margin={"l": 45, "r": 20, "t": 50, "b": 45},
    )
    return fig


def build_comparison_metrics_figure(approaches: List[Dict[str, Any]], has_ground_truth: bool) -> go.Figure:
    """Порівняльний графік Precision / Recall / F1 / PR-AUC або кількості виявлених індикаторів без розмітки."""
    if not approaches:
        return _empty_figure(
            "Порівняння 6 підходів",
            "Натисніть кнопку запуску порівняння для обчислення показників.",
        )

    labels = [str(a.get("approach_label", "")) for a in approaches]

    if not has_ground_truth:
        anomalies = [int(a.get("anomalies_detected") or 0) for a in approaches]
        processed = [int(a.get("processed_entities") or 0) for a in approaches]
        fig = go.Figure(
            data=[
                go.Bar(name="Оброблено сутностей", x=labels, y=processed, marker_color="#6c757d"),
                go.Bar(name="Виявлено потенційних індикаторів", x=labels, y=anomalies, marker_color="#fd7e14"),
            ]
        )
        fig.update_layout(
            barmode="group",
            title="Порівняння без ground_truth: операційна активність (класифікаційні метрики відсутні)",
            template="plotly_white",
            yaxis={"title": "Кількість сутностей"},
            height=360,
            margin={"l": 45, "r": 20, "t": 55, "b": 70},
        )
        return fig

    fig = go.Figure(
        data=[
            go.Bar(name="Precision", x=labels, y=[a.get("precision") or 0.0 for a in approaches], marker_color="#0d6efd"),
            go.Bar(name="Recall", x=labels, y=[a.get("recall") or 0.0 for a in approaches], marker_color="#20c997"),
            go.Bar(name="F1-score", x=labels, y=[a.get("f1_score") or 0.0 for a in approaches], marker_color="#6f42c1"),
            go.Bar(name="PR-AUC", x=labels, y=[a.get("pr_auc") or 0.0 for a in approaches], marker_color="#fd7e14"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Порівняння метрик якості класифікації (Precision, Recall, F1, PR-AUC)",
        template="plotly_white",
        yaxis={"range": [0, 1.08], "title": "Значення метрики"},
        height=370,
        margin={"l": 45, "r": 20, "t": 55, "b": 70},
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def build_comparison_runtime_figure(approaches: List[Dict[str, Any]]) -> go.Figure:
    """Графік часу виконання, повторних перевірок і збоїв для 6 підходів."""
    if not approaches:
        return _empty_figure("Час виконання та повторні перевірки", "Немає даних порівняння.")

    labels = [str(a.get("approach_label", "")) for a in approaches]
    runtimes = [float(a.get("runtime_seconds") or 0.0) for a in approaches]
    revs = [int(a.get("reverification_count") or 0) for a in approaches]

    fig = go.Figure(
        data=[
            go.Bar(name="Час виконання (с)", x=labels, y=runtimes, marker_color="#0dcaf0", yaxis="y"),
            go.Scatter(
                name="Повторні перевірки (reverify)",
                x=labels,
                y=revs,
                mode="lines+markers",
                marker={"size": 9, "color": "#dc3545"},
                yaxis="y2",
            ),
        ]
    )
    fig.update_layout(
        title="Час виконання та активність консенсусних переперевірок",
        template="plotly_white",
        yaxis={"title": "Час (сек)"},
        yaxis2={"title": "Кількість переперевірок", "overlaying": "y", "side": "right", "rangemode": "tozero"},
        height=330,
        margin={"l": 45, "r": 45, "t": 50, "b": 65},
        legend={"orientation": "h", "y": -0.25},
    )
    return fig
