"""API error type. Rendered as HTTP 422 {"error": <code>, "detail": <message>}."""
from __future__ import annotations


class ApiError(Exception):
    def __init__(self, error: str, detail: str) -> None:
        super().__init__(detail)
        self.error = error
        self.detail = detail