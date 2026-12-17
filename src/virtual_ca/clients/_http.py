"""Shared HTTP helpers for gateway clients (retry policy, backoff, errors)."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

import httpx

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class RetryExhaustedError(RuntimeError):
    """Raised when transport-level retries are exhausted without a response."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"request failed after {attempts} attempt(s): {last_error}")
        self.attempts = attempts
        self.last_error = last_error


def backoff_delay(attempt: int, *, base: float = 1.0) -> float:
    """Exponential backoff with jitter for a 0-based ``attempt`` index."""
    if base <= 0:
        return 0.0
    return (2.0**attempt) * base + random.random() * base


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Return the ``Retry-After`` header value in seconds, if numeric."""
    header = response.headers.get("retry-after")
    if header is None:
        return None
    try:
        value = float(header)
    except ValueError:
        return None
    return value if value >= 0 else None


def error_detail(response: httpx.Response) -> str:
    """Best-effort error message from a non-200 gateway response body."""
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return str(error["message"])[:300]
        if isinstance(error, str):
            return error[:300]
    text = response.text.strip()
    return text[:300]


async def post_json_with_retry(
    *,
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    max_retries: int,
    backoff_base: float,
    logger: logging.Logger,
    label: str,
) -> tuple[httpx.Response, int]:
    """POST JSON with bounded retry on retryable statuses and transport errors.

    Returns ``(response, attempts_used)``. A non-200 response is returned only
    after retryable-status retries are exhausted (caller decides how to report
    it). Transport-level failure after exhaustion raises
    :class:`RetryExhaustedError`. At most ``max_retries + 1`` attempts are made.
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            if attempts > max_retries:
                raise RetryExhaustedError(attempts=attempts, last_error=exc) from exc
            logger.warning(
                "%s transport error (attempt %d/%d): %s", label, attempts, max_retries + 1, exc
            )
            await asyncio.sleep(backoff_delay(attempts - 1, base=backoff_base))
            continue
        if response.status_code in RETRYABLE_STATUS_CODES and attempts <= max_retries:
            delay = retry_after_seconds(response)
            if delay is None:
                delay = backoff_delay(attempts - 1, base=backoff_base)
            logger.warning(
                "%s retryable status %d (attempt %d/%d), retrying in %.2fs",
                label,
                response.status_code,
                attempts,
                max_retries + 1,
                delay,
            )
            await asyncio.sleep(delay)
            continue
        return response, attempts
