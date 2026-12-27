"""Human-facing routes for the complete local orchestrator workflow."""

from __future__ import annotations

import hmac
import secrets
from dataclasses import asdict
from typing import Any, Dict, List, Mapping

from flask import Blueprint, abort, current_app, jsonify, redirect, render_template, request, session, url_for

from orchestrator.models import IdeationMode, PipelineStage, PublicationStatus
from orchestrator.runtime import resume_session
from orchestrator.session_store import SessionCorruptError, SessionNotFoundError, list_sessions, load_session

from .forms import form_values, parse_new_content
from .operations import OperationConflictError, OperationManager, is_valid_operation_id
from .preferences import UiPreferenceStore, parse_preferences_form
from .presenters import concept_is_reviewable, present_session_card, present_session_detail
from .provider_profiles import PROFILES, STANDARD_PROFILE_KEYS, cli_availability, preferred_profile
from .security import is_valid_session_id, request_origin_is_allowed, require_csrf


ui = Blueprint("ui", __name__)


def _sessions_directory():
    return current_app.config["SESSIONS_DIR"]


def _operations() -> OperationManager:
    return current_app.extensions["operation_manager"]


def _preferences() -> UiPreferenceStore:
    return current_app.extensions["ui_preference_store"]


def _profile_choices(selected: str) -> Dict[str, Any]:
    keys = list(STANDARD_PROFILE_KEYS)
    if selected in PROFILES and selected not in keys:
        keys.insert(0, selected)
    return {key: PROFILES[key] for key in keys}


def _inventory() -> List[Dict[str, Any]]:
    sessions = list_sessions(directory=_sessions_directory())
    return sorted(sessions, key=lambda item: item.get("modified_timestamp", 0), reverse=True)


def _session_cards() -> List[Dict[str, Any]]:
    cards = []
    for item in _inventory():
        session_id = item.get("session_id", "")
        if not is_valid_session_id(session_id):
            cards.append(present_session_card(item, error="The saved session has an invalid identifier."))
            continue
        try:
            state = load_session(session_id, directory=_sessions_directory())
        except (SessionCorruptError, SessionNotFoundError):
            cards.append(present_session_card(item, error="The saved session could not be read."))
            continue
        cards.append(present_session_card(item, state))
    return cards


def _load_valid_session(session_id: str):
    if not is_valid_session_id(session_id):
        abort(404)
    try:
        return load_session(session_id, directory=_sessions_directory())
    except SessionNotFoundError:
        abort(404)
    except SessionCorruptError:
        abort(422)


def _continue_url(state: Any) -> str:
    """Map persisted engine state to its human-actionable UI without mutating it."""
    if state.pipeline_stage == PipelineStage.CATEGORY_ROUTING:
        return url_for("ui.category_selection", session_id=state.session_id)
    if state.pipeline_stage == PipelineStage.AWAITING_CONCEPT_SELECTION:
        return url_for("ui.concept_selection", session_id=state.session_id)
    if state.pipeline_stage == PipelineStage.SCRIPT_CONTEXT_CHECK:
        return url_for("ui.direction_selected", session_id=state.session_id)
    if state.pipeline_stage in {PipelineStage.SCRIPT_REVIEW, PipelineStage.PLACEHOLDER_RESOLUTION, PipelineStage.READY_TO_SHOOT}:
        return url_for("ui.script_result", session_id=state.session_id)
    return url_for("ui.session_detail", session_id=state.session_id)


def _stored_or_submitted_profile(session_id: str) -> str:
    stored = _operations().profile_for_session(session_id)
    if stored in PROFILES:
        return stored
    submitted = request.form.get("provider_profile", "").lower()
    if submitted not in PROFILES:
        abort(400)
    return submitted


def _resolvable_item_ids(state: Any) -> set[str]:
    detail = present_session_detail(state)
    return {item["item_id"] for item in detail["readiness"]["resolution_items"]}


def _concept_by_id(state: Any, concept_id: str, *, require_reviewable: bool = False) -> Dict[str, Any]:
    for concept in state.concept_loop.creator_concepts:
        if isinstance(concept_id, str) and concept.get("concept_id") == concept_id:
            if require_reviewable and not concept_is_reviewable(concept):
                abort(409)
            return concept
    abort(400)


def _validate_mixed_route_csrf() -> None:
    supplied = request.form.get("csrf_token", "")
    if not supplied or not hmac.compare_digest(str(session.get("csrf_token", "")), supplied):
        abort(403)
    if not request_origin_is_allowed():
        abort(403)


@ui.get("/")
def home():
    cards = _session_cards()
    recent = next((card for card in cards if not card.get("error")), None)
    return render_template("home.html", title="Home", recent=recent)


@ui.route("/settings", methods=["GET", "POST"])
def settings():
    preferences = _preferences().load()
    error = None
    if request.method == "POST":
        _validate_mixed_route_csrf()
        try:
            preferences = parse_preferences_form(request.form)
            _preferences().save(preferences)
            return redirect(url_for("ui.settings", saved="1"), code=303)
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "settings.html",
        title="Settings",
        preferences=preferences,
        standard_profiles={key: PROFILES[key] for key in STANDARD_PROFILE_KEYS},
        cli_status=cli_availability(),
        saved=request.args.get("saved") == "1",
        error=error,
    ), (422 if error else 200)


@ui.route("/new", methods=["GET", "POST"])
def new_content():
    saved_preferences = _preferences().load()
    values: Dict[str, Any] = {
        "ideation_mode": "OPEN", "requested_category": "AUTO",
        "provider_profile": saved_preferences.resolved_profile, "language": "en",
    }
    errors: Dict[str, str] = {}
    if request.method == "POST":
        _validate_mixed_route_csrf()
        values = form_values(request.form)
        try:
            parsed = parse_new_content(request.form)
            session_id = f"session_{secrets.token_hex(6)}"
            direction_data = asdict(parsed.direction)
            direction_data["ideation_mode"] = parsed.direction.ideation_mode.value
            op = _operations().create(
                kind="START_SESSION", session_id=session_id,
                provider_profile=parsed.provider_profile,
                ideation_mode=parsed.direction.ideation_mode.value,
                category=parsed.brief["requested_category"].value,
                payload={"brief": parsed.brief, "creative_direction": direction_data},
                idempotency_key=request.form.get("submission_id", ""),
            )
            return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)
        except ValueError as exc:
            message = str(exc)
            if "core_idea" in message.lower():
                errors["core_idea"] = "Core Idea is required for DIRECTED mode."
            elif "brand" in message.lower():
                errors["brand"] = "Brand is required."
            elif "product" in message.lower():
                errors["product"] = "Product is required."
            else:
                errors["form"] = message
    return render_template(
        "new_content.html", title="New Content", values=values, errors=errors,
        profiles=_profile_choices(values["provider_profile"]), submission_id=secrets.token_hex(16),
    ), (422 if errors else 200)


@ui.get("/operations/<operation_id>")
def operation_progress(operation_id: str):
    if not is_valid_operation_id(operation_id):
        abort(404)
    try:
        op = _operations().get(operation_id)
    except KeyError:
        abort(404)
    titles = {
        "START_SESSION": "Creating your concepts",
        "SUBMIT_CATEGORY": "Creating your concepts",
        "SELECT_CONCEPT": "Locking your direction",
        "CONTINUE_SCRIPT": "Generating your script",
        "REQUEST_SCRIPT_REVISION": "Revising your script",
        "APPROVE_SCRIPT": "Checking production readiness",
        "RESOLVE_PUBLICATION_ITEM": "Saving your resolution",
        "CONFIRM_PUBLICATION": "Confirming publication",
    }
    return render_template(
        "operation.html", title=titles.get(op.kind, "Working on your session"),
        operation=op, profile=PROFILES[op.provider_profile],
    )


@ui.get("/api/operations/<operation_id>")
def operation_status(operation_id: str):
    if not is_valid_operation_id(operation_id):
        abort(404)
    try:
        op = _operations().get(operation_id)
    except KeyError:
        abort(404)
    return jsonify({"state": op.state, "error_message": op.error_message,
                    "debug_detail": op.debug_detail, "redirect_url": op.redirect_path})


@ui.post("/operations/<operation_id>/retry")
@require_csrf
def retry_operation(operation_id: str):
    if not is_valid_operation_id(operation_id):
        abort(404)
    try:
        op = _operations().retry(operation_id)
    except KeyError:
        abort(404)
    except OperationConflictError:
        return redirect(url_for("ui.operation_progress", operation_id=operation_id), code=303)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.get("/sessions")
def sessions():
    return render_template("sessions.html", title="Sessions", sessions=_session_cards())


@ui.get("/sessions/<session_id>")
def session_detail(session_id: str):
    state = _load_valid_session(session_id)
    inventory_by_id: Mapping[str, Dict[str, Any]] = {item.get("session_id"): item for item in _inventory()}
    inventory = inventory_by_id.get(session_id)
    if inventory is None:
        abort(404)
    detail = present_session_detail(state, inventory.get("modified_timestamp"))
    return render_template("session_detail.html", title=f"{detail['brand']} — {detail['product']}", detail=detail)


@ui.get("/sessions/<session_id>/continue")
def continue_session(session_id: str):
    state = _load_valid_session(session_id)
    return redirect(_continue_url(state), code=302)


@ui.get("/sessions/<session_id>/category")
def category_selection(session_id: str):
    state = _load_valid_session(session_id)
    result = resume_session(session_id, sessions_dir=_sessions_directory())
    if result.current_stage != PipelineStage.CATEGORY_ROUTING:
        abort(409)
    return render_template("category_selection.html", title="Choose the video’s job",
                           detail=present_session_detail(state), session_id=session_id,
                           submission_id=secrets.token_hex(16))


@ui.post("/sessions/<session_id>/category")
@require_csrf
def submit_category(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.CATEGORY_ROUTING:
        abort(409)
    category = request.form.get("category", "").upper()
    if category not in {"A", "B", "C"}:
        abort(400)
    profile = _operations().profile_for_session(session_id)
    if profile not in PROFILES:
        abort(409)
    try:
        op = _operations().create(
            kind="SUBMIT_CATEGORY", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value, category=category,
            payload={"category": category}, idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.get("/sessions/<session_id>/concepts")
def concept_selection(session_id: str):
    state = _load_valid_session(session_id)
    result = resume_session(session_id, sessions_dir=_sessions_directory())
    if result.current_stage != PipelineStage.AWAITING_CONCEPT_SELECTION:
        abort(409)
    directed = state.creative_direction.ideation_mode == IdeationMode.DIRECTED
    return render_template("concept_selection.html", title="Choose a direction",
                           detail=present_session_detail(state), session_id=session_id,
                           candidate_label="Execution" if directed else "Concept")


@ui.post("/sessions/<session_id>/concepts/confirm")
@require_csrf
def confirm_concept(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.AWAITING_CONCEPT_SELECTION:
        abort(409)
    concept_id = request.form.get("concept_id", "")
    _concept_by_id(state, concept_id, require_reviewable=True)
    detail = present_session_detail(state)
    concept = next(item for item in detail["concepts"] if item["concept_id"] == concept_id)
    return render_template("confirm_concept.html", title="Confirm direction", concept=concept,
                           session_id=session_id, submission_id=secrets.token_hex(16),
                           candidate_label="execution" if state.creative_direction.ideation_mode == IdeationMode.DIRECTED else "concept")


@ui.post("/sessions/<session_id>/concepts/select")
@require_csrf
def select_concept(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.AWAITING_CONCEPT_SELECTION:
        abort(409)
    concept_id = request.form.get("concept_id", "")
    _concept_by_id(state, concept_id, require_reviewable=True)
    profile = _operations().profile_for_session(session_id) or "codex"
    try:
        op = _operations().create(
            kind="SELECT_CONCEPT", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={"concept_id": concept_id}, idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.get("/sessions/<session_id>/direction-selected")
def direction_selected(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.SCRIPT_CONTEXT_CHECK or state.selected_concept_state is None:
        abort(409)
    profile_key = _operations().profile_for_session(session_id)
    return render_template(
        "direction_selected.html", title="Direction selected",
        detail=present_session_detail(state), profile=PROFILES.get(profile_key),
        profiles={key: PROFILES[key] for key in STANDARD_PROFILE_KEYS},
        submission_id=secrets.token_hex(16),
    )


@ui.post("/sessions/<session_id>/script/generate")
@require_csrf
def generate_script(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.SCRIPT_CONTEXT_CHECK or state.selected_concept_state is None:
        abort(409)
    profile = _stored_or_submitted_profile(session_id)
    try:
        op = _operations().create(
            kind="CONTINUE_SCRIPT", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={}, idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.get("/sessions/<session_id>/script")
def script_result(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage == PipelineStage.SCRIPT_CONTEXT_CHECK:
        return redirect(url_for("ui.direction_selected", session_id=session_id), code=302)
    if state.pipeline_stage not in {PipelineStage.SCRIPT_REVIEW, PipelineStage.PLACEHOLDER_RESOLUTION, PipelineStage.READY_TO_SHOOT}:
        abort(409)
    detail = present_session_detail(state)
    return render_template(
        "script_result.html", title=f"Script — {detail['brand']}", detail=detail,
        submission_id=secrets.token_hex(16),
    )


@ui.post("/sessions/<session_id>/script/revise")
@require_csrf
def revise_script(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.SCRIPT_REVIEW:
        abort(409)
    feedback = request.form.get("feedback", "").strip()
    if len(feedback) > 4000:
        abort(400)
    profile = _operations().profile_for_session(session_id) or preferred_profile()
    try:
        op = _operations().create(
            kind="REQUEST_SCRIPT_REVISION", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={"feedback": feedback or None},
            idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.post("/sessions/<session_id>/script/approve")
@require_csrf
def approve_script_route(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.SCRIPT_REVIEW:
        abort(409)
    profile = _operations().profile_for_session(session_id) or preferred_profile()
    try:
        op = _operations().create(
            kind="APPROVE_SCRIPT", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={}, idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.post("/sessions/<session_id>/readiness/resolve")
@require_csrf
def resolve_readiness_item(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage not in {PipelineStage.PLACEHOLDER_RESOLUTION, PipelineStage.READY_TO_SHOOT}:
        abort(409)
    item_id = request.form.get("item_id", "").strip()
    if item_id not in _resolvable_item_ids(state):
        abort(400)
    resolution = request.form.get("resolution", "").lower()
    if resolution not in {"verified", "replaced", "removed", "resolved"}:
        abort(400)
    profile = _operations().profile_for_session(session_id) or preferred_profile()
    try:
        op = _operations().create(
            kind="RESOLVE_PUBLICATION_ITEM", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={"item_id": item_id, "resolution": resolution,
                     "notes": request.form.get("notes", "").strip()[:500]},
            idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)


@ui.get("/sessions/<session_id>/publication")
def publication_confirmation(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.READY_TO_SHOOT:
        abort(409)
    if state.readiness_matrix.publication_status == PublicationStatus.READY_TO_PUBLISH:
        return redirect(url_for("ui.script_result", session_id=session_id), code=302)
    return render_template(
        "publication_confirmation.html", title="Confirm publication",
        detail=present_session_detail(state), submission_id=secrets.token_hex(16),
    )


@ui.post("/sessions/<session_id>/publication")
@require_csrf
def confirm_publication(session_id: str):
    state = _load_valid_session(session_id)
    if state.pipeline_stage != PipelineStage.READY_TO_SHOOT:
        abort(409)
    if state.readiness_matrix.publication_status == PublicationStatus.READY_TO_PUBLISH:
        abort(409)
    if request.form.get("human_confirmation") != "yes":
        abort(400)
    profile = _operations().profile_for_session(session_id) or preferred_profile()
    try:
        op = _operations().create(
            kind="CONFIRM_PUBLICATION", session_id=session_id, provider_profile=profile,
            ideation_mode=state.creative_direction.ideation_mode.value,
            category=state.content_brief.requested_category.value,
            payload={"notes": request.form.get("notes", "").strip()[:500]},
            idempotency_key=request.form.get("submission_id", ""),
        )
    except OperationConflictError:
        abort(409)
    return redirect(url_for("ui.operation_progress", operation_id=op.operation_id), code=303)
