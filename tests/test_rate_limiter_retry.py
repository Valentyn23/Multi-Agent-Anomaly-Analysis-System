"""Unit-тести для RateLimiter та RetryPolicy."""

import time
import unittest
from unittest.mock import patch

from src.collectors.exceptions import ServerTemporaryError
from src.collectors.rate_limiter import RateLimiter
from src.collectors.retry import RetryPolicy


class TestRateLimiter(unittest.TestCase):
    """Тести алгоритму Token Bucket."""

    def test_invalid_params_raise(self):
        with self.assertRaises(ValueError):
            RateLimiter(requests_per_second=0.0)
        with self.assertRaises(ValueError):
            RateLimiter(requests_per_second=1.0, burst_capacity=0)

    @patch("time.sleep")
    def test_acquire_waits_when_tokens_exhausted(self, mock_sleep):
        rl = RateLimiter(requests_per_second=2.0, burst_capacity=1)
        self.assertEqual(rl.acquire(), 0.0)
        rl.tokens = 0.0
        rl.last_update = time.monotonic()
        wait = rl.acquire()
        self.assertGreater(wait, 0.0)
        mock_sleep.assert_called_once()

    @patch("time.sleep")
    def test_handle_429_sleeps_and_resets_tokens(self, mock_sleep):
        rl = RateLimiter(requests_per_second=5.0, burst_capacity=5)
        rl.handle_429(retry_after=3.5)
        mock_sleep.assert_called_once_with(3.5)
        self.assertEqual(rl.tokens, 0.0)


class TestRetryPolicy(unittest.TestCase):
    """Тести політики повторних спроб та експоненційної затримки."""

    def test_exponential_backoff_and_cap(self):
        rp = RetryPolicy(max_retries=4, initial_backoff=1.0, max_backoff=5.0, backoff_multiplier=2.0, jitter=False)
        self.assertEqual(rp.compute_delay(0), 1.0)
        self.assertEqual(rp.compute_delay(1), 2.0)
        self.assertEqual(rp.compute_delay(2), 4.0)
        self.assertEqual(rp.compute_delay(3), 5.0)
        self.assertEqual(rp.compute_delay(0, custom_retry_after=12.0), 12.0)

    @patch("time.sleep")
    def test_non_retryable_exception_not_retried(self, mock_sleep):
        rp = RetryPolicy(max_retries=3)
        calls = 0

        def fail_fast():
            nonlocal calls
            calls += 1
            raise ValueError("bad input")

        with self.assertRaises(ValueError):
            rp.execute(fail_fast)
        self.assertEqual(calls, 1)
        mock_sleep.assert_not_called()

    @patch("time.sleep")
    def test_exhausted_retries_raise_last_exception(self, mock_sleep):
        rp = RetryPolicy(max_retries=2, initial_backoff=0.1, jitter=False)
        calls = 0

        def always_fail():
            nonlocal calls
            calls += 1
            raise ServerTemporaryError("down", status_code=502)

        with self.assertRaises(ServerTemporaryError):
            rp.execute(always_fail)
        self.assertEqual(calls, 3)  # 1 initial + 2 retries
        self.assertEqual(mock_sleep.call_count, 2)
