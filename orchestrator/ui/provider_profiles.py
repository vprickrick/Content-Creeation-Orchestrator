"""Explicit, allow-listed model profiles for the local UI."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from orchestrator.agent_harness import ModelExecutor
from orchestrator.providers import CodexCliExecutor, GeminiCliExecutor


@dataclass(frozen=True)
class ProviderProfile:
    value: str
    label: str
    creator_provider: str
    critic_provider: str
    creator_model: str
    critic_model: str

    @property
    def transport(self) -> str:
        transports = {
            "gemini": "Gemini CLI",
            "codex": "Codex CLI",
        }
        creator = transports[self.creator_provider]
        critic = transports[self.critic_provider]
        return creator if creator == critic else f"{creator} + {critic}"

    @property
    def creator_transport(self) -> str:
        return "Gemini CLI" if self.creator_provider == "gemini" else "Codex CLI"

    @property
    def critic_transport(self) -> str:
        return "Gemini CLI" if self.critic_provider == "gemini" else "Codex CLI"


PROFILES: Dict[str, ProviderProfile] = {
    "gemini": ProviderProfile(
        value="gemini",
        label="Gemini CLI",
        creator_provider="gemini",
        critic_provider="gemini",
        creator_model="gemini-3.8-flash-high",
        critic_model="gemini-3.1-pro-high",
    ),
    "codex": ProviderProfile(
        value="codex",
        label="Codex",
        creator_provider="codex",
        critic_provider="codex",
        creator_model="gpt-5.6-sol",
        critic_model="gpt-5.6-sol",
    ),
    "gemini_codex": ProviderProfile(
        value="gemini_codex",
        label="Custom — Gemini Creator + Codex Critic",
        creator_provider="gemini",
        critic_provider="codex",
        creator_model="gemini-3.8-flash-high",
        critic_model="gpt-5.6-sol",
    ),
    "codex_gemini": ProviderProfile(
        value="codex_gemini",
        label="Custom — Codex Creator + Gemini Critic",
        creator_provider="codex",
        critic_provider="gemini",
        creator_model="gpt-5.6-sol",
        critic_model="gemini-3.1-pro-high",
    ),
}

STANDARD_PROFILE_KEYS = ("gemini", "codex")


def profile_key_for_selection(creator_provider: str, critic_provider: str) -> str:
    """Maps an allow-listed Creator/Critic pairing to its UI-only profile key."""
    key_by_pair = {
        ("gemini", "gemini"): "gemini",
        ("codex", "codex"): "codex",
        ("gemini", "codex"): "gemini_codex",
        ("codex", "gemini"): "codex_gemini",
    }
    try:
        return key_by_pair[(creator_provider, critic_provider)]
    except KeyError as exc:
        raise ValueError("Choose valid Creator and Critic providers.") from exc


def cli_availability() -> Dict[str, Dict[str, Any]]:
    """Reports local executable presence without invoking a CLI or changing auth."""
    return {
        "gemini": {"executable": "agy", "available": shutil.which("agy") is not None},
        "codex": {"executable": "codex", "available": shutil.which("codex") is not None},
    }


def preferred_profile() -> str:
    """Reflect a configured CLI preference without changing the environment."""
    configured = (os.getenv("CREATOR_PROVIDER") or os.getenv("MODEL_PROVIDER") or "").lower()
    if configured in {"gemini-cli", "gemini", "agy"}:
        return "gemini"
    if configured in {"codex-cli", "codex"}:
        return "codex"
    return "codex"


def build_profile_executors(profile: str) -> Tuple[ModelExecutor, ModelExecutor]:
    """Construct the exact Creator and Critic executors for an allowed profile."""
    selected = PROFILES.get(profile)
    if selected is None:
        raise ValueError("Unknown model profile.")

    def build(provider: str, model: str) -> ModelExecutor:
        if provider == "gemini":
            return GeminiCliExecutor(model=model)
        if provider == "codex":
            return CodexCliExecutor(model=model)
        raise ValueError("Unknown provider.")

    return (
        build(selected.creator_provider, selected.creator_model),
        build(selected.critic_provider, selected.critic_model),
    )
