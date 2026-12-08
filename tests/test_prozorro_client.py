"""Unit-тести для ProzorroClient: HTTP-запити, параметри, таймаути та мапінг помилок."""

import json
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from src.collectors.exceptions import (
    DataValidationError,
    NetworkConnectionError,
    ProzorroAPIError,
    RateLimitExceededError,
    ResourceNotFoundError,
    ServerTemporaryError,
)
from src.collectors.prozorro_client import ProzorroClient
from src.collectors.rate_limiter import RateLimiter
from src.collectors.retry import RetryPolicy


class FakeHTTPResponse:
    """Мок HTTP-відповіді для urllib.request.urlopen."""

    def __init__(self, status: int, body: dict | str):
        self.status = status
        self._body = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestProzorroClient(unittest.TestCase):
    """Тести клієнта Prozorro API v2.5."""

    def _make_client(self, max_retries: int = 0) -> ProzorroClient:
        return ProzorroClient(
            base_url="https://public.api.openprocurement.org/api/2.5",
            timeout=5.0,
            rate_limiter=RateLimiter(requests_per_second=100.0, burst_capacity=100),
            retry_policy=RetryPolicy(max_retries=max_retries, initial_backoff=0.01, jitter=False),
        )

    @patch("urllib.request.urlopen")
    def test_get_tenders_page_success(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(
            200,
            {
                "data": [{"id": "t_001", "dateModified": "2026-11-18T10:00:00+02:00"}],
                "next_page": {"offset": "1796737603.803.1.abc"},
            },
        )
        res = self._make_client().get_tenders_page(limit=10, offset="100.0", descending=True, opt_fields=["status"])
        self.assertEqual(len(res["data"]), 1)
        req_url = mock_urlopen.call_args[0][0].full_url
        self.assertIn("limit=10", req_url)
        self.assertIn("offset=100.0", req_url)
        self.assertIn("descending=1", req_url)
        self.assertIn("opt_fields=status", req_url)

    @patch("urllib.request.urlopen")
    def test_get_tender_details_success(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(200, {"data": {"id": "uuid123", "status": "complete"}})
        res = self._make_client().get_tender_details("uuid123")
        self.assertEqual(res["data"]["id"], "uuid123")
        self.assertTrue(mock_urlopen.call_args[0][0].full_url.endswith("/tenders/uuid123"))

    def test_get_tender_details_empty_id_raises(self):
        with self.assertRaises(ValueError):
            self._make_client().get_tender_details("   ")

    @patch("urllib.request.urlopen")
    def test_http_404_raises_resource_not_found(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="https://api/tenders/missing", code=404, msg="Not Found", hdrs={}, fp=BytesIO(b"missing")
        )
        with self.assertRaises(ResourceNotFoundError) as ctx:
            self._make_client().get_tender_details("missing")
        self.assertEqual(ctx.exception.status_code, 404)

    @patch("urllib.request.urlopen")
    def test_http_400_raises_non_retryable_api_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="https://api/tenders", code=400, msg="Bad Request", hdrs={}, fp=BytesIO(b"bad")
        )
        with self.assertRaises(ProzorroAPIError) as ctx:
            self._make_client(max_retries=2).get_tenders_page()
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(mock_urlopen.call_count, 1)

    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_http_503_retries_then_succeeds(self, mock_urlopen, _sleep):
        mock_urlopen.side_effect = [
            HTTPError(url="https://api/tenders", code=503, msg="Unavailable", hdrs={}, fp=BytesIO(b"err")),
            FakeHTTPResponse(200, {"data": [], "next_page": {}}),
        ]
        res = self._make_client(max_retries=2).get_tenders_page()
        self.assertEqual(res["data"], [])
        self.assertEqual(mock_urlopen.call_count, 2)

    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_http_429_respects_retry_after_and_retries(self, mock_urlopen, mock_sleep):
        hdrs = MagicMock()
        hdrs.get.return_value = "2"
        mock_urlopen.side_effect = [
            HTTPError(url="https://api/tenders", code=429, msg="Too Many Requests", hdrs=hdrs, fp=BytesIO(b"limit")),
            FakeHTTPResponse(200, {"data": [{"id": "ok"}], "next_page": {}}),
        ]
        res = self._make_client(max_retries=1).get_tenders_page()
        self.assertEqual(res["data"][0]["id"], "ok")
        self.assertTrue(mock_sleep.called)

    @patch("urllib.request.urlopen")
    def test_invalid_json_raises_validation_error(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(200, "{broken json")
        with self.assertRaises(DataValidationError):
            self._make_client().get_tenders_page()

    @patch("urllib.request.urlopen")
    def test_url_error_raises_network_error(self, mock_urlopen):
        mock_urlopen.side_effect = URLError("Timeout")
        with self.assertRaises(NetworkConnectionError):
            self._make_client().get_tenders_page()
