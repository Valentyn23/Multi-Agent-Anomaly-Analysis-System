"""Керування частотою запитів до Prozorro API (Rate Limiting)."""

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class RateLimiter:
    """Потокобезпечний алгоритм Token Bucket для обмеження частоти API-запитів."""

    def __init__(
        self,
        requests_per_second: float = 3.0,
        burst_capacity: int = 5,
    ) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second має бути більшим за 0")
        if burst_capacity <= 0:
            raise ValueError("burst_capacity має бути більшим за 0")

        self.rate: float = float(requests_per_second)
        self.capacity: float = float(burst_capacity)
        self.tokens: float = float(burst_capacity)
        self.last_update: float = time.monotonic()
        self._lock: threading.Lock = threading.Lock()

    def acquire(self) -> float:
        """Отримує токен на запит. За відсутності вільних токенів очікує потрібний час."""
        sleep_duration = 0.0
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self.last_update)
            self.last_update = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

            if self.tokens < 1.0:
                sleep_duration = (1.0 - self.tokens) / self.rate
                self.tokens = 0.0
                self.last_update = now + sleep_duration
            else:
                self.tokens -= 1.0

        if sleep_duration > 0.0:
            logger.debug("RateLimiter: очікування %.3f с перед запитом до API", sleep_duration)
            time.sleep(sleep_duration)

        return sleep_duration

    def handle_429(self, retry_after: Optional[float] = None, default_delay: float = 5.0) -> None:
        """Обнуляє корзину токенів та виконує паузу при отриманні HTTP 429."""
        delay = retry_after if (retry_after is not None and retry_after > 0) else default_delay
        logger.warning("RateLimiter: отримано HTTP 429, пауза %.2f с", delay)
        time.sleep(delay)
        with self._lock:
            self.tokens = 0.0
            self.last_update = time.monotonic()
