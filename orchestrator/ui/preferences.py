"""Allow-listed, machine-local preferences for the human-facing UI."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from .provider_profiles import STANDARD_PROFILE_KEYS, preferred_profile, profile_key_for_selection


PREFERENCES_FILENAME = "ui_preferences.json"
PREFERENCE_FIELDS = {
    "csrf_token",
    "default_profile",
    "advanced_enabled",
    "creator_provider",
    "critic_provider",
}


@dataclass(frozen=True)
class UiPreferences:
    default_profile: str
    advanced_enabled: bool = False
    creator_provider: str = "codex"
    critic_provider: str = "codex"

    @property
    def resolved_profile(self) -> str:
        if not self.advanced_enabled:
            return self.default_profile
        return profile_key_for_selection(self.creator_provider, self.critic_provider)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "default_profile": self.default_profile,
            "advanced_enabled": self.advanced_enabled,
            "creator_provider": self.creator_provider,
            "critic_provider": self.critic_provider,
        }


def default_preferences() -> UiPreferences:
    profile = preferred_profile()
    return UiPreferences(
        default_profile=profile,
        creator_provider=profile,
        critic_provider=profile,
    )


def default_preferences_path() -> Path:
    """Keeps machine-specific preferences outside the repository by default."""
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ShortFormContentOrchestrator" / PREFERENCES_FILENAME
    return Path.home() / ".short-form-content-orchestrator" / PREFERENCES_FILENAME


def parse_preferences_form(form: Mapping[str, Any]) -> UiPreferences:
    unexpected = sorted(set(form.keys()) - PREFERENCE_FIELDS)
    if unexpected:
        raise ValueError("Unexpected settings field submitted.")

    default_profile = str(form.get("default_profile", "")).lower()
    creator_provider = str(form.get("creator_provider", default_profile)).lower()
    critic_provider = str(form.get("critic_provider", default_profile)).lower()
    advanced_raw = str(form.get("advanced_enabled", "")).lower()
    if default_profile not in STANDARD_PROFILE_KEYS:
        raise ValueError("Choose a valid default model profile.")
    if creator_provider not in STANDARD_PROFILE_KEYS or critic_provider not in STANDARD_PROFILE_KEYS:
        raise ValueError("Choose valid Creator and Critic providers.")
    if advanced_raw not in {"", "on"}:
        raise ValueError("Invalid advanced settings value.")

    return UiPreferences(
        default_profile=default_profile,
        advanced_enabled=advanced_raw == "on",
        creator_provider=creator_provider,
        critic_provider=critic_provider,
    )


class UiPreferenceStore:
    """Atomic JSON storage limited to non-secret, allow-listed UI choices."""

    def __init__(self, path: Optional[Union[str, Path]] = None) -> None:
        self.path = Path(path) if path is not None else default_preferences_path()

    def load(self) -> UiPreferences:
        fallback = default_preferences()
        try:
            if self.path.stat().st_size > 64 * 1024:
                return fallback
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return fallback
            if data.get("version") != 1:
                return fallback
            default_profile = data.get("default_profile")
            creator_provider = data.get("creator_provider")
            critic_provider = data.get("critic_provider")
            advanced_enabled = data.get("advanced_enabled")
            if default_profile not in STANDARD_PROFILE_KEYS:
                return fallback
            if creator_provider not in STANDARD_PROFILE_KEYS or critic_provider not in STANDARD_PROFILE_KEYS:
                return fallback
            if not isinstance(advanced_enabled, bool):
                return fallback
            return UiPreferences(
                default_profile=default_profile,
                advanced_enabled=advanced_enabled,
                creator_provider=creator_provider,
                critic_provider=critic_provider,
            )
        except (OSError, ValueError, TypeError):
            return fallback

    def save(self, preferences: UiPreferences) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.parent / f".{self.path.name}.{secrets.token_hex(4)}.tmp"
        temp.write_text(
            json.dumps(preferences.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp, self.path)
