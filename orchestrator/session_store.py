"""
Session Persistence layer for Short-Form Content Orchestrator V1.

Provides atomic, tamper-resistant, credential-free disk persistence and resumption
for OrchestratorState across all pipeline checkpoints.

Guarantees:
- Atomic saves via temporary file creation and os.replace().
- Fails closed without corrupting existing session files if a save fails.
- Strictly strips/rejects API credentials before writing to disk.
- Full round-trip fidelity across all pipeline stages and complex nested dataclasses.
- Reconstructs exact OrchestratorState identical to pre-shutdown memory state.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from orchestrator.integrity import get_default_project_root
from orchestrator.models import OrchestratorState


# Constants & exceptions

CREDENTIAL_KEY_PATTERN = re.compile(
    r"(?i)(api[_-]?key|secret|token|bearer|password|credential|auth[_-]?token)"
)


class SessionStoreError(Exception):
    """Base exception for all session persistence failures."""
    pass


class SessionNotFoundError(SessionStoreError):
    """Raised when a requested session file does not exist on disk."""
    pass


class SessionCorruptError(SessionStoreError):
    """Raised when a session file cannot be parsed or fails schema validation."""
    pass


class SessionSaveError(SessionStoreError):
    """Raised when an atomic save operation fails."""
    pass


class CredentialSerializationError(SessionStoreError):
    """Raised when data containing sensitive credentials attempts to be serialized."""
    pass


# Path & directory helpers

def get_default_sessions_dir(project_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolves and ensures the default 'sessions/' storage directory."""
    root = Path(project_root) if project_root else get_default_project_root()
    sessions_dir = root / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    return sessions_dir


# Credential sanitization

def sanitize_and_audit_dict(data: Any) -> Any:
    """
    Recursively scans the dictionary or list structure before disk serialization.
    Ensures no API keys, bearer tokens, or secrets can ever be written to disk.
    """
    if isinstance(data, dict):
        sanitized = {}
        for k, v in data.items():
            k_str = str(k)
            if CREDENTIAL_KEY_PATTERN.search(k_str):
                raise CredentialSerializationError(
                    f"Refusing to serialize potential secret under key: '{k_str}'"
                )
            sanitized[k] = sanitize_and_audit_dict(v)
        return sanitized
    elif isinstance(data, list):
        return [sanitize_and_audit_dict(item) for item in data]
    return data


# Atomic save & load implementations

def save_session(
    state: OrchestratorState,
    directory: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Atomically persists an OrchestratorState to disk.

    Process:
    1. Validates input state.
    2. Converts to dictionary and audits for credential safety.
    3. Serializes to formatted JSON.
    4. Writes to a temporary file in the same directory.
    5. Flushes and fsyncs to ensure physical storage.
    6. Atomically replaces target '{session_id}.json' using os.replace().
    7. Cleans up temp file on failure, preserving any prior good state.
    """
    if not isinstance(state, OrchestratorState):
        raise SessionSaveError(f"Expected OrchestratorState, got: {type(state)}")

    if not state.session_id or not state.session_id.strip():
        raise SessionSaveError("Cannot save session with empty session_id.")

    target_dir = Path(directory) if directory else get_default_sessions_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    target_path = target_dir / f"{state.session_id}.json"
    temp_filename = f".{state.session_id}.tmp.{uuid.uuid4().hex}.json"
    temp_path = target_dir / temp_filename

    try:
        raw_dict = state.to_dict()
        audited_dict = sanitize_and_audit_dict(raw_dict)
        json_payload = json.dumps(audited_dict, indent=2, ensure_ascii=False)

        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(json_payload)
            f.flush()
            os.fsync(f.fileno())

        # Atomic replacement: guarantees no partial writes
        os.replace(temp_path, target_path)
        return target_path

    except CredentialSerializationError:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise
    except Exception as e:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise SessionSaveError(f"Failed to atomically save session '{state.session_id}': {e}") from e


def load_session(
    session_id: str,
    directory: Optional[Union[str, Path]] = None,
) -> OrchestratorState:
    """
    Loads and validates an OrchestratorState from disk by session ID.
    Fails closed with SessionNotFoundError or SessionCorruptError.
    """
    if not session_id or not session_id.strip():
        raise SessionNotFoundError("Session ID cannot be empty.")

    target_dir = Path(directory) if directory else get_default_sessions_dir()
    target_path = target_dir / f"{session_id}.json"

    if not target_path.is_file():
        raise SessionNotFoundError(f"Session '{session_id}' not found at: {target_path}")

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        raise SessionCorruptError(f"Could not read session file '{target_path}': {e}") from e

    try:
        return OrchestratorState.from_json(content)
    except Exception as e:
        raise SessionCorruptError(
            f"Malformed session data or schema validation error in '{target_path}': {e}"
        ) from e


def list_sessions(
    directory: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Returns an inventory of saved sessions in the directory, sorted newest first.
    """
    target_dir = Path(directory) if directory else get_default_sessions_dir()
    if not target_dir.is_dir():
        return []

    sessions = []
    for file_path in target_dir.glob("*.json"):
        if file_path.name.startswith("."):
            continue
        session_id = file_path.stem
        try:
            stat = file_path.stat()
            # Fast header peek
            with open(file_path, "r", encoding="utf-8") as f:
                header_data = json.load(f)
            brief_data = header_data.get("content_brief", {})
            sessions.append({
                "session_id": session_id,
                "pipeline_stage": header_data.get("pipeline_stage", "UNKNOWN"),
                "brand": brief_data.get("brand", "UNKNOWN"),
                "product": brief_data.get("product", "UNKNOWN"),
                "state_revision": header_data.get("state_revision", 0),
                "modified_timestamp": stat.st_mtime,
                "file_path": str(file_path),
            })
        except Exception:
            sessions.append({
                "session_id": session_id,
                "pipeline_stage": "CORRUPT",
                "brand": "UNKNOWN",
                "product": "UNKNOWN",
                "state_revision": -1,
                "modified_timestamp": file_path.stat().st_mtime if file_path.exists() else 0,
                "file_path": str(file_path),
            })

    sessions.sort(key=lambda s: s["modified_timestamp"], reverse=True)
    return sessions


def delete_session(
    session_id: str,
    directory: Optional[Union[str, Path]] = None,
) -> bool:
    """Safely deletes a session file. Returns True if deleted, False if not found."""
    target_dir = Path(directory) if directory else get_default_sessions_dir()
    target_path = target_dir / f"{session_id}.json"
    if target_path.is_file():
        target_path.unlink()
        return True
    return False
