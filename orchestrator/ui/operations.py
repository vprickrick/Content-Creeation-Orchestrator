"""Serialized, durable UI operations around the public runtime API."""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from orchestrator.models import CreativeDirection, PipelineStage
from orchestrator.providers import (
    LiveProviderNotConfiguredError,
    ProviderAuthError,
    ProviderError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from orchestrator.runtime import (
    approve_script,
    confirm_for_publication,
    confirm_publication_item,
    continue_script_loop,
    request_script_revision,
    start_session,
    submit_category_selection,
    submit_concept_selection,
)

from .provider_profiles import PROFILES, build_profile_executors
from .security import is_valid_session_id


OPERATION_ID_PATTERN = re.compile(r"^op_[a-f0-9]{24}$")
ACTIVE_STATES = {"QUEUED", "RUNNING"}
TERMINAL_STATES = {"SUCCEEDED", "FAILED"}


def is_valid_operation_id(value: Any) -> bool:
    return isinstance(value, str) and bool(OPERATION_ID_PATTERN.fullmatch(value))


def _friendly_error(exc: Exception, profile: str) -> str:
    label = PROFILES.get(profile, PROFILES["codex"]).label
    if isinstance(exc, ProviderAuthError):
        return f"{label} CLI is not signed in. Open {label} and sign in, then try again."
    if isinstance(exc, ProviderRateLimitError):
        return f"{label} is currently busy. Your work has been preserved; you can retry."
    if isinstance(exc, ProviderTimeoutError):
        return f"{label} took too long to respond. Your work has been preserved; you can retry."
    if isinstance(exc, (ProviderNetworkError, LiveProviderNotConfiguredError)):
        return f"{label} is not available on this computer right now. Check the local CLI, then retry."
    if isinstance(exc, ProviderError):
        return f"{label} could not complete this model run. Your work has been preserved; you can retry."
    return "The operation could not be completed. Your saved session was not replaced; you can retry."


def _redirect_for_stage(session_id: str, stage: Any) -> str:
    raw = stage.value if hasattr(stage, "value") else str(stage)
    if raw == PipelineStage.CATEGORY_ROUTING.value:
        return f"/sessions/{session_id}/category"
    if raw == PipelineStage.AWAITING_CONCEPT_SELECTION.value:
        return f"/sessions/{session_id}/concepts"
    if raw == PipelineStage.SCRIPT_CONTEXT_CHECK.value:
        return f"/sessions/{session_id}/direction-selected"
    if raw in {PipelineStage.SCRIPT_REVIEW.value, PipelineStage.PLACEHOLDER_RESOLUTION.value, PipelineStage.READY_TO_SHOOT.value}:
        return f"/sessions/{session_id}/script"
    return f"/sessions/{session_id}"


@dataclass
class Operation:
    operation_id: str
    kind: str
    session_id: str
    provider_profile: str
    ideation_mode: str
    category: str
    payload: Dict[str, Any]
    idempotency_key: str
    state: str = "QUEUED"
    error_message: Optional[str] = None
    debug_detail: Optional[str] = None
    redirect_path: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Operation":
        return cls(**{name: data[name] for name in cls.__dataclass_fields__ if name in data})


class OperationConflictError(RuntimeError):
    pass


class OperationManager:
    """One daemon worker serializes every state-changing runtime call."""

    def __init__(
        self,
        sessions_dir: Path,
        *,
        executor_factory: Callable = build_profile_executors,
        start_runtime: Callable = start_session,
        category_runtime: Callable = submit_category_selection,
        selection_runtime: Callable = submit_concept_selection,
        script_runtime: Callable = continue_script_loop,
        revision_runtime: Callable = request_script_revision,
        approval_runtime: Callable = approve_script,
        item_runtime: Callable = confirm_publication_item,
        publication_runtime: Callable = confirm_for_publication,
        start_worker: bool = True,
    ) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.data_dir = self.sessions_dir / ".ui"
        self.operations_dir = self.data_dir / "operations"
        self.operations_dir.mkdir(parents=True, exist_ok=True)
        self._executor_factory = executor_factory
        self._start_runtime = start_runtime
        self._category_runtime = category_runtime
        self._selection_runtime = selection_runtime
        self._script_runtime = script_runtime
        self._revision_runtime = revision_runtime
        self._approval_runtime = approval_runtime
        self._item_runtime = item_runtime
        self._publication_runtime = publication_runtime
        self._lock = threading.RLock()
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._operations: Dict[str, Operation] = {}
        self._by_idempotency: Dict[str, str] = {}
        self._active_sessions: Dict[str, str] = {}
        self._load_existing()
        self._thread: Optional[threading.Thread] = None
        if start_worker:
            self._thread = threading.Thread(target=self._run, name="orchestrator-ui-worker", daemon=True)
            self._thread.start()

    def _load_existing(self) -> None:
        for path in self.operations_dir.glob("op_*.json"):
            try:
                op = Operation.from_dict(json.loads(path.read_text(encoding="utf-8")))
                if not is_valid_operation_id(op.operation_id):
                    continue
                if op.state in ACTIVE_STATES:
                    op.state = "FAILED"
                    op.error_message = "The app restarted before this operation finished. Your work has been preserved; retry when ready."
                    op.debug_detail = "Interrupted by local UI restart."
                    op.updated_at = time.time()
                    self._write(op)
                self._operations[op.operation_id] = op
                self._by_idempotency[op.idempotency_key] = op.operation_id
            except (OSError, ValueError, TypeError, KeyError):
                continue

    def _write(self, op: Operation) -> None:
        target = self.operations_dir / f"{op.operation_id}.json"
        temp = self.operations_dir / f".{op.operation_id}.{secrets.token_hex(4)}.tmp"
        temp.write_text(json.dumps(op.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, target)

    def _write_profile(self, session_id: str, profile: str) -> None:
        target = self.data_dir / "provider_profiles.json"
        profiles: Dict[str, str] = {}
        if target.is_file():
            try:
                profiles = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                profiles = {}
        profiles[session_id] = profile
        temp = self.data_dir / f".profiles.{secrets.token_hex(4)}.tmp"
        temp.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        os.replace(temp, target)

    def profile_for_session(self, session_id: str) -> Optional[str]:
        target = self.data_dir / "provider_profiles.json"
        try:
            value = json.loads(target.read_text(encoding="utf-8")).get(session_id)
            return value if value in PROFILES else None
        except (OSError, ValueError, AttributeError):
            return None

    def create(
        self,
        *,
        kind: str,
        session_id: str,
        provider_profile: str,
        ideation_mode: str,
        category: str,
        payload: Dict[str, Any],
        idempotency_key: str,
    ) -> Operation:
        if kind not in {
            "START_SESSION", "SUBMIT_CATEGORY", "SELECT_CONCEPT",
            "CONTINUE_SCRIPT", "REQUEST_SCRIPT_REVISION", "APPROVE_SCRIPT",
            "RESOLVE_PUBLICATION_ITEM", "CONFIRM_PUBLICATION",
        }:
            raise ValueError("Unknown operation kind.")
        if not is_valid_session_id(session_id):
            raise ValueError("Invalid session identifier.")
        if provider_profile not in PROFILES:
            raise ValueError("Unknown model profile.")
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("Invalid submission identifier.")
        with self._lock:
            previous = self._by_idempotency.get(idempotency_key)
            if previous:
                return self._operations[previous]
            if session_id in self._active_sessions:
                raise OperationConflictError("This session already has an operation in progress.")
            op = Operation(
                operation_id=f"op_{secrets.token_hex(12)}",
                kind=kind,
                session_id=session_id,
                provider_profile=provider_profile,
                ideation_mode=ideation_mode,
                category=category,
                payload=payload,
                idempotency_key=idempotency_key,
            )
            self._operations[op.operation_id] = op
            self._by_idempotency[idempotency_key] = op.operation_id
            self._active_sessions[session_id] = op.operation_id
            self._write(op)
            self._queue.put(op.operation_id)
            return op

    def retry(self, operation_id: str) -> Operation:
        with self._lock:
            op = self.get(operation_id)
            if op.state != "FAILED":
                raise OperationConflictError("Only failed operations can be retried.")
            if op.session_id in self._active_sessions:
                raise OperationConflictError("This session already has an operation in progress.")
            op.state = "QUEUED"
            op.error_message = None
            op.debug_detail = None
            op.redirect_path = None
            op.updated_at = time.time()
            self._active_sessions[op.session_id] = op.operation_id
            self._write(op)
            self._queue.put(op.operation_id)
            return op

    def get(self, operation_id: str) -> Operation:
        if not is_valid_operation_id(operation_id):
            raise KeyError(operation_id)
        with self._lock:
            if operation_id not in self._operations:
                raise KeyError(operation_id)
            return self._operations[operation_id]

    def _run(self) -> None:
        while True:
            operation_id = self._queue.get()
            if operation_id is None:
                self._queue.task_done()
                return
            self._execute(operation_id)
            self._queue.task_done()

    def _execute(self, operation_id: str) -> None:
        with self._lock:
            op = self._operations[operation_id]
            op.state = "RUNNING"
            op.updated_at = time.time()
            self._write(op)
        try:
            if op.kind == "START_SESSION":
                creator, critic = self._executor_factory(op.provider_profile)
                result = self._start_runtime(
                    op.payload["brief"],
                    creator_executor=creator,
                    critic_executor=critic,
                    session_id=op.session_id,
                    sessions_dir=self.sessions_dir,
                    creative_direction=CreativeDirection(**op.payload["creative_direction"]),
                )
            elif op.kind == "SUBMIT_CATEGORY":
                creator, critic = self._executor_factory(op.provider_profile)
                result = self._category_runtime(
                    op.session_id,
                    op.payload["category"],
                    creator_executor=creator,
                    critic_executor=critic,
                    sessions_dir=self.sessions_dir,
                )
            elif op.kind == "SELECT_CONCEPT":
                result = self._selection_runtime(
                    op.session_id,
                    op.payload["concept_id"],
                    sessions_dir=self.sessions_dir,
                )
            elif op.kind == "CONTINUE_SCRIPT":
                creator, critic = self._executor_factory(op.provider_profile)
                result = self._script_runtime(
                    op.session_id,
                    creator_executor=creator,
                    critic_executor=critic,
                    sessions_dir=self.sessions_dir,
                )
            elif op.kind == "REQUEST_SCRIPT_REVISION":
                creator, critic = self._executor_factory(op.provider_profile)
                result = self._revision_runtime(
                    op.session_id,
                    user_feedback=op.payload.get("feedback"),
                    creator_executor=creator,
                    critic_executor=critic,
                    sessions_dir=self.sessions_dir,
                )
            elif op.kind == "APPROVE_SCRIPT":
                result = self._approval_runtime(op.session_id, sessions_dir=self.sessions_dir)
            elif op.kind == "RESOLVE_PUBLICATION_ITEM":
                result = self._item_runtime(
                    op.session_id,
                    op.payload["item_id"],
                    resolution=op.payload["resolution"],
                    notes=op.payload.get("notes", ""),
                    sessions_dir=self.sessions_dir,
                )
            else:
                result = self._publication_runtime(
                    op.session_id,
                    human_confirmation=True,
                    confirmation_notes=op.payload.get("notes", ""),
                    sessions_dir=self.sessions_dir,
                )
            with self._lock:
                op.state = "SUCCEEDED"
                op.redirect_path = _redirect_for_stage(result.session_id, result.current_stage)
                op.updated_at = time.time()
                self._write_profile(result.session_id, op.provider_profile)
                self._write(op)
        except Exception as exc:  # Boundary converts errors into durable, safe UI state.
            with self._lock:
                op.state = "FAILED"
                op.error_message = _friendly_error(exc, op.provider_profile)
                op.debug_detail = f"{type(exc).__name__}: {exc}"
                op.updated_at = time.time()
                self._write(op)
        finally:
            with self._lock:
                self._active_sessions.pop(op.session_id, None)

    def wait(self, timeout: float = 5.0) -> bool:
        """Test helper: wait until the queue drains without exposing worker internals."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return False
