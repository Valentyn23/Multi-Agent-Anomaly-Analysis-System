"""HTTP-клієнт до офіційного публічного API Prozorro / OpenProcurement v2.5."""

import http.client
import json
import logging
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import certifi

from src.collectors.exceptions import (
    DataValidationError,
    NetworkConnectionError,
    ProzorroAPIError,
    RateLimitExceededError,
    ResourceNotFoundError,
    ServerTemporaryError,
)
from src.collectors.rate_limiter import RateLimiter
from src.collectors.retry import RetryPolicy
from src.config import settings

logger = logging.getLogger(__name__)


class ProzorroClient:
    """Надійний клієнт для читання стрічки змін та деталей закупівель Prozorro API v2.5."""

    DEFAULT_USER_AGENT = "MultiAgentAnomalyAnalysisSystem/1.0"

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        rate_limiter: Optional[RateLimiter] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        self.base_url = (base_url or settings.PROZORRO_API_BASE_URL).rstrip("/")
        self.timeout = timeout if timeout is not None else settings.COLLECTOR_TIMEOUT
        self.rate_limiter = rate_limiter or RateLimiter(requests_per_second=settings.COLLECTOR_RATE_LIMIT)
        self.retry_policy = retry_policy or RetryPolicy(max_retries=settings.COLLECTOR_MAX_RETRIES)
        env_ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
        ca_file = env_ca if (env_ca and os.path.exists(env_ca)) else certifi.where()
        self._ssl_context = ssl.create_default_context(cafile=ca_file)

    def _execute_http_request(self, url: str) -> Dict[str, Any]:
        """Виконує один HTTP GET запит до API, валідує статус-код та JSON."""
        self.rate_limiter.acquire()

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl_context) as response:
                status_code = response.status
                raw_text = response.read().decode("utf-8")

                if status_code != 200:
                    raise ProzorroAPIError(
                        f"Неочікуваний HTTP-статус: {status_code}",
                        status_code=status_code,
                        url=url,
                        response_body=raw_text[:500],
                    )

                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise DataValidationError(f"Помилка декодування JSON від {url}: {exc}") from exc

                if not isinstance(data, dict):
                    raise DataValidationError(f"Очікувався JSON-об'єкт, отримано {type(data).__name__}")

                return data

        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8")
            except Exception:
                pass

            if exc.code == 429:
                retry_after: Optional[float] = None
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                if retry_hdr:
                    try:
                        retry_after = float(retry_hdr)
                    except ValueError:
                        retry_after = None
                self.rate_limiter.handle_429(retry_after)
                raise RateLimitExceededError(
                    "Перевищено ліміт запитів до Prozorro API (HTTP 429)",
                    retry_after=retry_after,
                    url=url,
                    response_body=body[:500],
                ) from exc

            if exc.code == 404:
                raise ResourceNotFoundError(
                    f"Ресурс не знайдено: {url}",
                    url=url,
                    response_body=body[:500],
                ) from exc

            if 500 <= exc.code < 600:
                raise ServerTemporaryError(
                    f"Тимчасова помилка сервера Prozorro API (HTTP {exc.code})",
                    status_code=exc.code,
                    url=url,
                    response_body=body[:500],
                ) from exc

            raise ProzorroAPIError(
                f"Клієнтська помилка Prozorro API (HTTP {exc.code})",
                status_code=exc.code,
                url=url,
                response_body=body[:500],
            ) from exc

        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise NetworkConnectionError(f"Мережевий збій при зверненні до {url}: {exc}") from exc

    def _request_with_retry(self, url: str) -> Dict[str, Any]:
        return self.retry_policy.execute(self._execute_http_request, url)

    def get_tenders_page(
        self,
        offset: Optional[str] = None,
        limit: int = 100,
        descending: bool = False,
        opt_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Отримує сторінку стрічки закупівель з GET /tenders."""
        params: Dict[str, Any] = {"limit": limit}
        if offset:
            params["offset"] = offset
        if descending:
            params["descending"] = 1
        if opt_fields:
            params["opt_fields"] = ",".join(opt_fields)

        query_str = urllib.parse.urlencode(params)
        url = f"{self.base_url}/tenders?{query_str}"
        logger.debug("GET стрічки закупівель: %s", url)
        return self._request_with_retry(url)

    def get_tender_details(self, tender_id: str) -> Dict[str, Any]:
        """Отримує повні деталі закупівлі за її UUID з GET /tenders/{id}."""
        if not tender_id or not isinstance(tender_id, str) or not tender_id.strip():
            raise ValueError("Некоректний ідентифікатор закупівлі tender_id")

        url = f"{self.base_url}/tenders/{tender_id.strip()}"
        logger.debug("GET деталей закупівлі: %s", url)
        return self._request_with_retry(url)
