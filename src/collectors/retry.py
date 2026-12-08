"""Політика повторних спроб (Retry з Exponential Backoff та Jitter)."""

import logging
import random
import time
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

from src.collectors.exceptions import (
    NetworkConnectionError,
    RateLimitExceededError,
    ServerTemporaryError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RetryPolicy:
    """Повторює тимчасово невдалі запити до API з експоненційною затримкою та джитером."""

    RETRYABLE_EXCEPTIONS: Tuple[Type[Exception], ...] = (
        ServerTemporaryError,
        RateLimitExceededError,
        NetworkConnectionError,
        TimeoutError,
        ConnectionError,
    )

    def __init__(
        self,
        max_retries: int = 4,
        initial_backoff: float = 1.0,
        max_backoff: float = 30.0,
        backoff_multiplier: float = 2.0,
        jitter: bool = True,
    ) -> None:
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.backoff_multiplier = backoff_multiplier
        self.jitter = jitter

    def compute_delay(self, attempt: int, custom_retry_after: Optional[float] = None) -> float:
        """Обчислює затримку (в секундах) для спроби з номером attempt (0-based)."""
        if custom_retry_after is not None and custom_retry_after > 0:
            return float(custom_retry_after)

        delay = min(self.max_backoff, self.initial_backoff * (self.backoff_multiplier ** attempt))
        if self.jitter:
            delay += random.uniform(0.0, delay * 0.3)
        return round(delay, 3)

    def execute(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Виконує функцію із захистом повторних спроб для тимчасових помилок."""
        attempt = 0
        while True:
            try:
                return func(*args, **kwargs)
            except self.RETRYABLE_EXCEPTIONS as exc:
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(
                        "Вичерпано спроби (%d/%d) для %s: %s",
                        attempt - 1,
                        self.max_retries,
                        getattr(func, "__name__", repr(func)),
                        exc,
                    )
                    raise

                retry_after = getattr(exc, "retry_after", None)
                delay = self.compute_delay(attempt - 1, custom_retry_after=retry_after)
                logger.warning(
                    "Спроба %d/%d (%s) не вдалася: %s. Повтор через %.2f с",
                    attempt,
                    self.max_retries,
                    getattr(func, "__name__", repr(func)),
                    exc,
                    delay,
                )
                time.sleep(delay)
