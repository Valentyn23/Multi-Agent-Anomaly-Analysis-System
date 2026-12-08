"""Конфігурація параметрів та порогів алгоритмів виявлення аномалій (Етап 7)."""

from typing import Literal, Union

from pydantic import BaseModel, Field


class IsolationForestConfig(BaseModel):
    """Параметри моделі машинного навчання Isolation Forest."""

    n_estimators: int = Field(default=100, ge=10)
    contamination: Union[float, Literal["auto"]] = Field(default=0.1)
    random_state: int = Field(default=42)
    max_samples: Union[int, float, Literal["auto"]] = Field(default="auto")
    min_companies: int = Field(
        default=15,
        ge=3,
        description="Мінімальна кількість валідних компаній для навчання Isolation Forest",
    )


class OneClassSVMConfig(BaseModel):
    """Параметри додаткового ML-детектора One-Class SVM (RBF-ядро)."""

    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = Field(default="rbf")
    nu: float = Field(
        default=0.1,
        gt=0.0,
        le=1.0,
        description="Очікувана верхня частка викидів та нижня межа опорних векторів",
    )
    gamma: Union[float, Literal["scale", "auto"]] = Field(default="scale")
    min_companies: int = Field(
        default=15,
        ge=3,
        description="Мінімальна кількість валідних компаній для навчання One-Class SVM",
    )


class StatisticalDetectorConfig(BaseModel):
    """Параметри статистичного детектора відхилень за Z-score."""

    z_score_threshold: float = Field(default=2.5, gt=0.0)
    min_samples: int = Field(
        default=15,
        ge=3,
        description="Мінімальна кількість валідних спостережень для статистичного оцінювання",
    )
    min_deviation_features: int = Field(
        default=1,
        ge=1,
        description="Мінімальна кількість ознак із |Z| >= порога для позначення аномалії",
    )


class GraphDetectorConfig(BaseModel):
    """Налаштовувані пороги графового детектора підозрілої взаємодії."""

    min_co_participations: int = Field(
        default=2,
        ge=1,
        description="Мінімальна кількість спільних торгів для оцінки частої взаємодії пари",
    )
    min_company_participations_for_pair: int = Field(
        default=2,
        ge=1,
        description="Мінімальна кількість участей хоча б однієї компанії, щоб пара не була тривіальною",
    )
    min_pair_co_rate: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Поріг індексу Жаккара спільної участі пари",
    )
    max_close_bid_diff_pct: float = Field(
        default=3.0,
        ge=0.0,
        description="Поріг незвично малої відносної різниці цін у спільних торгах (%)",
    )
    min_shared_wins_for_rotation: int = Field(
        default=2,
        ge=2,
        description="Мінімальна кількість спільних торгів для перевірки розподілу перемог",
    )
    min_common_neighbors: int = Field(
        default=1,
        ge=1,
        description="Мінімальна кількість спільних сусідів для індикатора кластерної близькості",
    )
    min_repeat_rate: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Поріг повторюваної ко-участі компанії з обмеженим колом партнерів",
    )
    min_company_participations_for_repeat: int = Field(
        default=2,
        ge=2,
        description="Мінімум участей компанії для оцінки повторюваності зв'язків",
    )
    anomaly_score_threshold: float = Field(
        default=0.4,
        gt=0.0,
        le=1.0,
        description="Мінімальний графовий score для встановлення is_anomaly=True",
    )


class AnomalyDetectionConfig(BaseModel):
    """Зведена конфігурація всіх детекторів Етапу 7."""

    isolation_forest: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    one_class_svm: OneClassSVMConfig = Field(default_factory=OneClassSVMConfig)
    statistical: StatisticalDetectorConfig = Field(default_factory=StatisticalDetectorConfig)
    graph: GraphDetectorConfig = Field(default_factory=GraphDetectorConfig)
