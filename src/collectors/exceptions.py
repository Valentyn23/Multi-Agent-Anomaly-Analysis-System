"""Спеціалізовані винятки модуля збору даних Prozorro."""

from typing import Optional


class CollectorError(Exception):
    """Базовий клас для всіх винятків підсистеми збору даних."""


class ProzorroAPIError(CollectorError):
    """Помилка взаємодії з Prozorro API."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        url: Optional[str] = None,
        response_body: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url
        self.response_body = response_body

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.status_code is not None:
            parts.append(f"HTTP Status: {self.status_code}")
        if self.url:
            parts.append(f"URL: {self.url}")
        return " | ".join(parts)


class RateLimitExceededError(ProzorroAPIError):
    """Помилка перевищення ліміту запитів (HTTP 429 Too Many Requests)."""

    def __init__(
        self,
        message: str,
        retry_after: Optional[float] = None,
        url: Optional[str] = None,
        response_body: Optional[str] = None,
    ) -> None:
        super().__init__(message, status_code=429, url=url, response_body=response_body)
        self.retry_after = retry_after


class ResourceNotFoundError(ProzorroAPIError):
    """Запитуваний ресурс не знайдено в Prozorro API (HTTP 404 Not Found)."""

    def __init__(self, message: str, url: Optional[str] = None, response_body: Optional[str] = None) -> None:
        super().__init__(message, status_code=404, url=url, response_body=response_body)


class ServerTemporaryError(ProzorroAPIError):
    """Тимчасова помилка сервера Prozorro API (HTTP 5xx)."""


class NetworkConnectionError(CollectorError):
    """Помилка мережевого з'єднання або вичерпання таймауту."""


class DataValidationError(CollectorError):
    """Помилка валідації або структурної відповідності даних від API."""


class PaginationError(CollectorError):
    """Помилка курсорної пагінації або виявлення циклу в стрічці API."""


class CheckpointError(CollectorError):
    """Помилка збереження, читання або валідації контрольної точки збору."""
