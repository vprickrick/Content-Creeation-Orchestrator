"""Small security helpers for the local mutation-capable UI."""

from __future__ import annotations

import re
import secrets
from functools import wraps
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

from flask import abort, request, session


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def is_valid_session_id(value: Any) -> bool:
    """Allow opaque session identifiers without permitting path traversal."""
    return isinstance(value, str) and bool(SESSION_ID_PATTERN.fullmatch(value))


def csrf_token() -> str:
    token = session.get("csrf_token")
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def request_origin_is_allowed() -> bool:
    """Accept same-origin requests and the sandboxed local in-app browser origin."""
    origin = request.headers.get("Origin")
    if origin == "null":
        host = urlsplit(request.host_url).hostname or ""
        remote = request.remote_addr or ""
        try:
            host_is_loopback = host == "localhost" or ip_address(host).is_loopback
            remote_is_loopback = ip_address(remote).is_loopback
        except ValueError:
            return False
        return host_is_loopback and remote_is_loopback
    if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
        return False
    referer = request.headers.get("Referer")
    return not referer or referer.startswith(request.host_url)


def require_csrf(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        expected = session.get("csrf_token", "")
        supplied = request.form.get("csrf_token", "") or request.headers.get("X-CSRF-Token", "")
        if not expected or not supplied or not secrets.compare_digest(str(expected), str(supplied)):
            abort(403)
        if not request_origin_is_allowed():
            abort(403)
        return view(*args, **kwargs)
    return wrapped
