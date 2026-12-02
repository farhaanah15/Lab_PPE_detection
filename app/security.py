"""Optional API-key auth. Disabled when API_KEY is empty."""
import secrets

from fastapi import Header, HTTPException, Query, WebSocket

from .config import settings


def _ok(key) -> bool:
    return bool(key) and secrets.compare_digest(key, settings.api_key)


def require_api_key(x_api_key: str | None = Header(None), api_key: str | None = Query(None)):
    if not settings.api_key:
        return
    if not _ok(x_api_key or api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def ws_key_ok(ws: WebSocket) -> bool:
    if not settings.api_key:
        return True
    return _ok(ws.query_params.get("api_key") or ws.headers.get("x-api-key"))
