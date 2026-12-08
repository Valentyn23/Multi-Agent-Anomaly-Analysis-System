"""Конфігурація мультиагентної системи виявлення аномалій (Етап 8)."""

from typing import Dict

from pydantic import BaseModel, Field


class BehavioralAgentConfig(BaseModel):
    """Параметри та пороги поведінкового агента (`BehavioralAgent`)."""

    min_participations: int = Field(
        default=3,
        ge=2,
        description="Мінімальна кількість участей компанії (не можна оцінювати за 1–2 торгами)",
    )
    high_win_rate_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Поріг незвично високого коефіцієнта перемог",
    )
    high_repeat_rate_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Поріг надмірно високої повторюваності участі з тими самими партнерами",
    )
    low_competition_threshold: float = Field(
        default=1.5,
        ge=0.0,
        description="Поріг нетипово малої середньої кількості конкурентів",
    )
    high_participation_volume_threshold: int = Field(
        default=10,
        ge=2,
        description="Поріг високої активності участей для оцінки дисбалансу участі/перемог",
    )
    max_limited_circle_neighbors: int = Field(
        default=2,
        ge=1,
        description="Максимум унікальних партнерів для індикатора обмеженого кола",
    )
    anomaly_score_threshold: float = Field(
        default=0.40,
        gt=0.0,
        le=1.0,
        description="Поріг score для встановлення is_anomaly=True у BehavioralAgent",
    )


class FusionConfig(BaseModel):
    """Параметри нормалізації оцінок, ваг та рівнів ризику для `FusionAgent`."""

    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "behavioral_agent": 1.0,
            "isolation_forest_agent": 1.0,
            "statistical_agent": 1.0,
            "graph_agent": 1.0,
        },
        description="Ваги аналітичних агентів при обчисленні зваженого fusion_score",
    )
    z_score_saturation_cap: float = Field(
        default=5.0,
        gt=0.0,
        description="Верхня межа насичення |Z| при нормалізації StatisticalAgent у [0.0, 1.0]",
    )
    medium_risk_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Нижній поріг середнього рівня ризику (medium)",
    )
    high_risk_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Нижній поріг високого рівня ризику (high)",
    )
    min_valid_agents: int = Field(
        default=1,
        ge=1,
        description="Мінімум валідних аналітичних агентів для формування рівня ризику",
    )


class MultiAgentConfig(BaseModel):
    """Зведена конфігурація мультиагентної системи Mesa (не дублює Етап 7)."""

    random_seed: int = Field(default=42, description="Seed для відтворюваності моделі Mesa")
    include_statistical_pairs: bool = Field(
        default=False,
        description="Чи виконувати у StatisticalAgent додатково Z-score аналіз пар компаній",
    )
    behavioral: BehavioralAgentConfig = Field(default_factory=BehavioralAgentConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
