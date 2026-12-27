"""Flask application factory for the local orchestrator UI."""

from __future__ import annotations

from pathlib import Path
import secrets
from typing import Optional, Union

from flask import Flask, render_template

from orchestrator.session_store import get_default_sessions_dir

from .routes import ui
from .operations import OperationManager
from .preferences import UiPreferenceStore, default_preferences_path
from .security import csrf_token


def create_app(
    sessions_dir: Optional[Union[str, Path]] = None,
    *,
    testing: bool = False,
    operation_manager: Optional[OperationManager] = None,
    preferences_path: Optional[Union[str, Path]] = None,
) -> Flask:
    app = Flask(__name__)
    resolved_sessions = Path(sessions_dir) if sessions_dir else get_default_sessions_dir()
    app.config.update(
        TESTING=testing,
        SESSIONS_DIR=resolved_sessions,
        SECRET_KEY=secrets.token_hex(32),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
        MAX_CONTENT_LENGTH=1024 * 1024,
    )
    app.extensions["operation_manager"] = operation_manager or OperationManager(resolved_sessions)
    resolved_preferences = (
        Path(preferences_path)
        if preferences_path is not None
        else (resolved_sessions / ".ui" / "ui_preferences.json" if testing else default_preferences_path())
    )
    app.extensions["ui_preference_store"] = UiPreferenceStore(resolved_preferences)
    app.jinja_env.globals["csrf_token"] = csrf_token
    app.register_blueprint(ui)

    @app.after_request
    def add_security_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "object-src 'none'; "
            "frame-src 'none'; "
            "base-uri 'none'; "
            "form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.errorhandler(404)
    def not_found(_error):
        return render_template(
            "error.html",
            title="Session not found",
            heading="That session is not available.",
            message="Check the session ID or return to the saved sessions list.",
        ), 404

    @app.errorhandler(500)
    def internal_error(_error):
        return render_template(
            "error.html",
            title="Unable to open page",
            heading="The page could not be loaded.",
            message="The saved session was not changed. Return to Sessions and try again.",
        ), 500

    @app.errorhandler(403)
    def forbidden(_error):
        return render_template(
            "error.html",
            title="Request not accepted",
            heading="That request could not be verified.",
            message="Return to the previous page and try again. No session data was changed.",
        ), 403

    return app
