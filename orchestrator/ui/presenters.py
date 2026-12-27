"""Read-only presentation adapters for persisted orchestrator state.

This module labels and groups existing values for display. It never mutates state,
routes workflow, or recalculates readiness.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from markupsafe import Markup
from markdown_it import MarkdownIt


_MARKDOWN = MarkdownIt(
    "commonmark",
    {
        "html": False,
        "linkify": False,
        "typographer": False,
        "breaks": True,
    },
)
_MARKDOWN.enable("table")
_MARKDOWN.disable("image")


PIPELINE_LABELS = {
    "CONCEPT_INTAKE": "Brief received",
    "CATEGORY_ROUTING": "Waiting for category selection",
    "REFERENCE_RETRIEVAL": "Finding creative references",
    "CREATOR_CONCEPT_GENERATION": "Creating concepts",
    "CRITIC_CONCEPT_EVALUATION": "Reviewing concepts",
    "CONCEPT_REVISION": "Refining concepts",
    "AWAITING_CONCEPT_SELECTION": "Waiting for concept selection",
    "SCRIPT_CONTEXT_CHECK": "Ready for script generation",
    "SCRIPT_GENERATION": "Generating script",
    "CRITIC_SCRIPT_EVALUATION": "Reviewing script",
    "SCRIPT_REVISION": "Refining script",
    "SCRIPT_REVIEW": "Waiting for script decision",
    "PLACEHOLDER_RESOLUTION": "Direction script — action required",
    "READY_TO_SHOOT": "Ready to shoot",
    "COMPLETED": "Complete",
    "CORRUPT": "Unavailable",
}

SCRIPT_STATUS_LABELS = {
    "DIRECTION_SCRIPT": "DIRECTION SCRIPT — ACTION REQUIRED",
    "READY_TO_SHOOT": "READY TO SHOOT",
}

PUBLICATION_STATUS_LABELS = {
    "NOT_READY": "NOT READY FOR PUBLICATION",
    "READY_TO_PUBLISH": "READY TO PUBLISH",
}

CATEGORY_LABELS = {
    "A": "A — Attention / Reach",
    "B": "B — Attachment / Story",
    "C": "C — Trust / Proof",
    "AUTO": "Auto — chosen from the brief",
    "UNLOCKED": "Not selected",
}

PROVENANCE_LABELS = {
    "REAL_SUPPLIED": "REAL / SUPPLIED",
    "VERIFY_BEFORE_PUBLISHING": "VERIFY BEFORE PUBLISHING",
    "CREATIVE_PLACEHOLDER": "CREATIVE PLACEHOLDER",
    "REENACTMENT_HYPOTHETICAL": "REENACTMENT / HYPOTHETICAL",
}

ASSET_LABELS = {
    "ASSET_CONFIRMED": "CONFIRMED",
    "NEEDS_CREATION": "NEEDS CREATION",
    "ASSET_UNKNOWN": "UNKNOWN",
}


def enum_value(value: Any, default: str = "") -> str:
    if isinstance(value, Enum):
        return str(value.value)
    if value is None:
        return default
    return str(value)


def is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().upper() != "UNKNOWN"
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


def render_markdown(value: Any) -> Markup:
    """Render untrusted model text with raw HTML and remote images disabled."""
    text = enum_value(value).strip()
    if not text:
        return Markup("")
    rendered = _MARKDOWN.render(text)
    rendered = re.sub(
        r"<(/?)h([1-6])>",
        lambda match: f"<{match.group(1)}h{min(int(match.group(2)) + 2, 6)}>",
        rendered,
    )
    return Markup(rendered)


def clean_asset_name(value: Any) -> str:
    """Remove stray Markdown emphasis markers from persisted asset labels."""
    text = str(value or "").replace("**", "").strip()
    return text if any(character.isalnum() for character in text) else ""


def format_saved_time(timestamp: Any) -> str:
    try:
        value = float(timestamp)
    except (TypeError, ValueError):
        return "Saved time unavailable"
    return datetime.fromtimestamp(value).astimezone().strftime("%b %d, %Y · %I:%M %p").replace(" 0", " ")


def pipeline_badge(value: Any) -> Dict[str, str]:
    raw = enum_value(value, "UNKNOWN")
    tone = "neutral"
    if raw == "READY_TO_SHOOT" or raw == "COMPLETED":
        tone = "positive"
    elif raw in {"CATEGORY_ROUTING", "AWAITING_CONCEPT_SELECTION", "SCRIPT_CONTEXT_CHECK", "SCRIPT_REVIEW"}:
        tone = "info"
    elif raw == "PLACEHOLDER_RESOLUTION":
        tone = "warning"
    elif raw == "CORRUPT":
        tone = "danger"
    return {"raw": raw, "label": PIPELINE_LABELS.get(raw, raw.replace("_", " ").title()), "tone": tone}


def script_status_badge(value: Any) -> Dict[str, str]:
    raw = enum_value(value, "DIRECTION_SCRIPT")
    return {
        "raw": raw,
        "label": SCRIPT_STATUS_LABELS.get(raw, raw.replace("_", " ")),
        "tone": "positive" if raw == "READY_TO_SHOOT" else "warning",
    }


def publication_status_badge(value: Any) -> Dict[str, str]:
    raw = enum_value(value, "NOT_READY")
    return {
        "raw": raw,
        "label": PUBLICATION_STATUS_LABELS.get(raw, raw.replace("_", " ")),
        "tone": "positive" if raw == "READY_TO_PUBLISH" else "warning",
    }


def mode_badge(direction: Any) -> Dict[str, str]:
    raw = enum_value(getattr(direction, "ideation_mode", None), "OPEN")
    return {"raw": raw, "label": raw, "tone": "accent" if raw == "DIRECTED" else "neutral"}


def category_label(state: Any) -> str:
    locked = getattr(getattr(state, "system_locked_state", None), "locked_category", None)
    if enum_value(locked) in {"A", "B", "C"}:
        raw = enum_value(locked)
    else:
        raw = enum_value(getattr(getattr(state, "content_brief", None), "locked_category", None), "UNLOCKED")
    return CATEGORY_LABELS.get(raw, raw)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if is_dataclass(value):
        return asdict(value)
    return {}


def _clean_none_text(value: Any) -> Optional[str]:
    if not is_present(value):
        return None
    text = enum_value(value).strip()
    if text.lower().rstrip(".") in {"none", "none identified", "n/a"}:
        return None
    return text


def present_session_card(
    inventory: Mapping[str, Any],
    state: Any = None,
    *,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    session_id = enum_value(inventory.get("session_id"), "Unknown session")
    saved_time = format_saved_time(inventory.get("modified_timestamp"))
    if state is None:
        return {
            "session_id": session_id,
            "brand": inventory.get("brand") or "Unavailable session",
            "product": inventory.get("product") or "Saved state could not be read",
            "saved_time": saved_time,
            "stage": pipeline_badge("CORRUPT"),
            "error": error or "This saved session could not be read.",
        }

    brief = state.content_brief
    direction = state.creative_direction
    mode = mode_badge(direction)
    core_idea = getattr(direction, "core_idea", None)
    business_goal = getattr(brief, "business_goal", None)
    selected = getattr(state, "selected_concept_state", None)
    summary = core_idea if mode["raw"] == "DIRECTED" and is_present(core_idea) else business_goal

    return {
        "session_id": state.session_id,
        "brand": brief.brand,
        "product": brief.product,
        "mode": mode,
        "summary_label": "Core idea" if mode["raw"] == "DIRECTED" and is_present(core_idea) else "Business goal",
        "summary": summary if is_present(summary) else "No summary supplied",
        "category": category_label(state),
        "stage": pipeline_badge(state.pipeline_stage),
        "selected_concept": getattr(selected, "concept_name", None) or "No concept selected",
        "script_status": script_status_badge(state.readiness_matrix.script_status),
        "publication_status": publication_status_badge(state.readiness_matrix.publication_status),
        "saved_time": saved_time,
        "error": None,
    }


def _present_brief(brief: Any) -> Dict[str, Any]:
    fields = [
        ("Business Goal", brief.business_goal),
        ("Audience", brief.audience),
        ("Platform", brief.platform),
        ("Desired Length", brief.desired_length),
        ("Tone", brief.tone),
        ("Language", brief.language),
        ("Call to Action", brief.cta),
        ("Notes", brief.other_notes),
    ]
    lists = [
        ("Product Facts", brief.product_facts),
        ("Known Story Facts", brief.known_story_facts),
        ("Available Assets", brief.available_assets),
        ("Unknown Assets", brief.unknown_assets),
        ("Constraints", brief.constraints),
        ("Production Limitations", brief.production_limitations),
        ("User References", brief.user_references),
    ]
    return {
        "fields": [{"label": label, "value": value} for label, value in fields if is_present(value)],
        "lists": [{"label": label, "items": list(items)} for label, items in lists if is_present(items)],
    }


def _present_direction(direction: Any) -> Dict[str, Any]:
    mode = mode_badge(direction)
    return {
        "mode": mode,
        "description": (
            "Creator developed executions around the supplied core idea."
            if mode["raw"] == "DIRECTED"
            else "Creator was allowed to invent concepts from the brief."
        ),
        "core_idea": getattr(direction, "core_idea", None),
        "must_preserve": list(getattr(direction, "must_preserve", None) or []),
        "desired_hook": getattr(direction, "desired_hook", None),
        "desired_ending": getattr(direction, "desired_ending", None),
        "must_avoid": list(getattr(direction, "must_avoid", None) or []),
    }


def _summary_is_meaningful(objective: Any, premise: Any, mechanism: Any) -> bool:
    """Fail closed when parser placeholders or heading fragments masquerade as content."""
    invalid = {
        "unknown", "none stated", "not stated", "none specified", "n/a", "na",
        "objective", "psychological objective", "psychological job",
        "premise", "core premise", "familiarity/relevance job",
        "hook", "hook mechanism", "key mechanism",
        "no premise supplied", "no key mechanism supplied",
    }

    def valid(value: Any, minimum: int) -> bool:
        text = str(value or "").strip()
        normalized = re.sub(r"[*_#:`]+", "", text).strip().lower().rstrip(":")
        normalized = re.sub(r"^(?:\d+|[a-z])[.)\-:]\s*", "", normalized).strip()
        if len(normalized) < minimum or normalized in invalid or normalized.startswith("&"):
            return False
        return any(character.isalnum() for character in normalized)

    return valid(objective, 3) and valid(premise, 8) and valid(mechanism, 8)


def concept_is_reviewable(concept: Mapping[str, Any]) -> bool:
    """A candidate is selectable only when exact human-reviewable content exists."""
    return bool(
        _clean_none_text(concept.get("raw_text"))
        or _summary_is_meaningful(
            concept.get("objective"),
            concept.get("premise"),
            concept.get("hook_mechanism"),
        )
    )


def _present_concepts(state: Any) -> List[Dict[str, Any]]:
    evaluations = {
        enum_value(item.get("concept_id")).lower(): item
        for item in state.concept_loop.critic_evaluations
        if isinstance(item, Mapping)
    }
    selected_id = enum_value(getattr(state.human_selection, "selected_concept_id", None)).lower()
    concepts: List[Dict[str, Any]] = []
    for number, concept in enumerate(state.concept_loop.creator_concepts, 1):
        concept_id = enum_value(concept.get("concept_id"), f"concept_{number}")
        evaluation = evaluations.get(concept_id.lower(), {})
        warning = _clean_none_text(evaluation.get("structural_problems") or evaluation.get("primary_risk"))
        opportunities = _clean_none_text(evaluation.get("optional_opportunities"))
        objective = concept.get("objective") or "Not stated"
        premise = concept.get("premise") or "No premise supplied"
        mechanism = concept.get("hook_mechanism") or "No key mechanism supplied"
        summary_available = _summary_is_meaningful(objective, premise, mechanism)
        raw_text = _clean_none_text(concept.get("raw_text"))
        concepts.append({
            "number": number,
            "concept_id": concept_id,
            "title": concept.get("concept_name") or f"Concept {number}",
            "objective": objective,
            "premise": premise,
            "mechanism": mechanism,
            "summary_available": summary_available,
            "verdict": evaluation.get("verdict_display") or evaluation.get("structural_verdict") or "Not evaluated",
            "fidelity": evaluation.get("core_idea_fidelity"),
            "warning": render_markdown(warning) if warning else None,
            "opportunities": render_markdown(opportunities) if opportunities else None,
            "full_text": render_markdown(raw_text) if raw_text else None,
            "reviewable": concept_is_reviewable(concept),
            "selected": bool(selected_id and selected_id == concept_id.lower()),
        })
    return concepts


def _present_selected_concept(state: Any) -> Optional[Dict[str, Any]]:
    selected = state.selected_concept_state
    if selected is None:
        return None
    source = next(
        (item for item in state.concept_loop.creator_concepts if item.get("concept_id") == selected.concept_id),
        {},
    )
    summary_available = _summary_is_meaningful(selected.objective, selected.premise, selected.hook_mechanism)
    raw_text = _clean_none_text(source.get("raw_text"))
    return {
        "concept_id": selected.concept_id,
        "title": selected.concept_name,
        "category": CATEGORY_LABELS.get(enum_value(selected.primary_category), enum_value(selected.primary_category)),
        "objective": enum_value(selected.objective).title(),
        "premise": selected.premise,
        "mechanism": selected.hook_mechanism,
        "progression": list(selected.progression),
        "amplifiers": list(selected.selected_amplifiers),
        "payoff": selected.payoff,
        "brand_integration": selected.brand_product_integration,
        "summary_available": summary_available,
        "full_text": render_markdown(raw_text) if raw_text else None,
    }


def _present_script_value(script: Any) -> Dict[str, Any]:
    script = script or {}
    if not isinstance(script, Mapping):
        return {"exists": False, "mode": None, "sections": [], "raw_html": None}

    key_sections = (
        ("Hook", "hook"),
        ("Spoken Audio", "spoken_dialogue"),
        ("On-Screen Text", "on_screen_text"),
        ("Timeline / Shot Plan", "visual_actions"),
        ("Editing Notes", "editing_notes"),
        ("Call to Action", "cta"),
        ("Payoff", "payoff"),
    )
    anchor_keys = ("spoken_dialogue", "on_screen_text", "visual_actions")
    structured_is_useful = any(is_present(script.get(key)) for key in anchor_keys)
    sections = []
    if structured_is_useful:
        for label, key in key_sections:
            value = script.get(key)
            if is_present(value):
                sections.append({"label": label, "html": render_markdown(value)})
        progression = script.get("progression")
        if is_present(progression):
            text = "\n".join(f"- {item}" for item in progression) if isinstance(progression, Sequence) and not isinstance(progression, str) else progression
            sections.append({"label": "Progression", "html": render_markdown(text)})

    raw_text = script.get("raw_text")
    return {
        "exists": bool(script),
        "mode": "structured" if structured_is_useful else "raw",
        "sections": sections,
        "raw_html": render_markdown(raw_text) if not structured_is_useful and is_present(raw_text) else None,
        "raw_available": is_present(raw_text),
    }


def _present_script(state: Any) -> Dict[str, Any]:
    return _present_script_value(state.script_loop.creator_script)


def _present_critic_value(critic: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(critic, Mapping) or not critic:
        return None
    structured = any(is_present(critic.get(key)) for key in ("structural_verdict", "structural_problems", "optional_opportunities"))
    return {
        "verdict": critic.get("verdict_display") or critic.get("structural_verdict"),
        "fidelity": critic.get("core_idea_fidelity"),
        "creative_score": critic.get("creative_effectiveness_score"),
        "technical_score": critic.get("technical_production_integrity_score"),
        "strongest_parts": render_markdown(critic.get("strongest_parts")) if is_present(critic.get("strongest_parts")) else None,
        "creative_problems": render_markdown(critic.get("creative_problems")) if is_present(critic.get("creative_problems")) else None,
        "revision_direction": render_markdown(critic.get("revision_direction")) if is_present(critic.get("revision_direction")) else None,
        "technical_issues": render_markdown(critic.get("technical_issues")) if is_present(critic.get("technical_issues")) else None,
        "reference_execution": render_markdown(critic.get("reference_execution")) if is_present(critic.get("reference_execution")) else None,
        "problems": render_markdown(critic.get("structural_problems")) if is_present(critic.get("structural_problems")) else None,
        "opportunities": render_markdown(critic.get("optional_opportunities")) if is_present(critic.get("optional_opportunities")) else None,
        "raw_html": render_markdown(critic.get("raw_text")) if not structured and is_present(critic.get("raw_text")) else None,
    }


def _present_critic(state: Any) -> Optional[Dict[str, Any]]:
    return _present_critic_value(state.script_loop.critic_script_evaluation)


def _present_script_iterations(state: Any) -> List[Dict[str, Any]]:
    result = []
    approved_version = state.script_loop.approved_version
    for item in state.script_loop.iterations:
        result.append({
            "version": item.version,
            "created_from_version": item.created_from_version,
            "user_feedback": item.user_feedback,
            "script": _present_script_value(item.creator_script),
            "critic": _present_critic_value(item.critic_evaluation),
            "approved": approved_version == item.version,
        })
    return result


def _present_provenance(state: Any) -> List[Dict[str, Any]]:
    script = state.script_loop.creator_script or {}
    raw_items = script.get("provenance_items") if isinstance(script, Mapping) else None
    if not raw_items and state.selected_concept_state:
        raw_items = state.selected_concept_state.provenance
    items = []
    for raw_item in raw_items or []:
        item = _as_mapping(raw_item)
        status = enum_value(item.get("fact_status"), "UNKNOWN")
        items.append({
            "claim": item.get("claim") or "Unnamed fact",
            "notes": item.get("notes"),
            "status": {
                "raw": status,
                "label": PROVENANCE_LABELS.get(status, status.replace("_", " ")),
                "tone": "positive" if status == "REAL_SUPPLIED" else "warning" if status == "VERIFY_BEFORE_PUBLISHING" else "neutral",
            },
        })
    return items


def _present_assets(state: Any) -> List[Dict[str, Any]]:
    script = state.script_loop.creator_script or {}
    raw_items = script.get("asset_items") if isinstance(script, Mapping) else None
    if not raw_items and state.selected_concept_state:
        raw_items = state.selected_concept_state.assets
    items = []
    for raw_item in raw_items or []:
        item = _as_mapping(raw_item)
        name = clean_asset_name(item.get("asset_name"))
        if not name:
            continue
        status = enum_value(item.get("asset_status"), "UNKNOWN")
        items.append({
            "name": name,
            "description": item.get("description"),
            "status": {
                "raw": status,
                "label": ASSET_LABELS.get(status, status.replace("_", " ")),
                "tone": "positive" if status == "ASSET_CONFIRMED" else "warning" if status == "ASSET_UNKNOWN" else "info",
            },
        })
    return items


def _present_readiness(state: Any) -> Dict[str, Any]:
    matrix = state.readiness_matrix
    script = state.script_loop.creator_script or {}
    conflicts = script.get("unresolved_conflicts", []) if isinstance(script, Mapping) else []
    unresolved_placeholders = []
    resolved_placeholders = []
    for item in state.script_loop.placeholder_resolutions:
        if not isinstance(item, Mapping):
            continue
        presented = {
            "item": item.get("item") or "Unnamed requirement",
            "requirement": item.get("remaining_requirement"),
            "action": enum_value(item.get("resolution_action")).replace("_", " ").title(),
        }
        (resolved_placeholders if item.get("is_resolved") else unresolved_placeholders).append(presented)

    resolution_items = []
    seen_resolution_items = set()

    def add_resolution_item(value: Any, kind: str) -> None:
        text = str(value or "").strip()
        if not text or text in seen_resolution_items:
            return
        seen_resolution_items.add(text)
        resolution_items.append({"item_id": text, "kind": kind})

    for value in matrix.unresolved_factual_claims:
        add_resolution_item(value, "Fact requiring attention")
    for value in matrix.asset_unknown:
        add_resolution_item(value, "Unknown real-world asset")
    for value in state.unresolved_issues:
        add_resolution_item(value, "Open issue")
    for value in unresolved_placeholders:
        add_resolution_item(value["item"], "Placeholder requirement")

    return {
        "script_status": script_status_badge(matrix.script_status),
        "publication_status": publication_status_badge(matrix.publication_status),
        "unresolved_issues": list(state.unresolved_issues),
        "unresolved_claims": list(matrix.unresolved_factual_claims),
        "asset_unknown": [name for value in matrix.asset_unknown if (name := clean_asset_name(value))],
        "needs_creation": [name for value in matrix.needs_creation if (name := clean_asset_name(value))],
        "asset_confirmed": [name for value in matrix.asset_confirmed if (name := clean_asset_name(value))],
        "provenance_conflicts": list(conflicts or []),
        "unresolved_placeholders": unresolved_placeholders,
        "resolved_placeholders": resolved_placeholders,
        "resolution_items": resolution_items,
    }


def present_session_detail(state: Any, modified_timestamp: Any = None) -> Dict[str, Any]:
    brief = state.content_brief
    return {
        "session_id": state.session_id,
        "brand": brief.brand,
        "product": brief.product,
        "mode": mode_badge(state.creative_direction),
        "category": category_label(state),
        "stage": pipeline_badge(state.pipeline_stage),
        "script_status": script_status_badge(state.readiness_matrix.script_status),
        "publication_status": publication_status_badge(state.readiness_matrix.publication_status),
        "saved_time": format_saved_time(modified_timestamp),
        "brief": _present_brief(brief),
        "direction": _present_direction(state.creative_direction),
        "concepts": _present_concepts(state),
        "selected_concept": _present_selected_concept(state),
        "script": _present_script(state),
        "critic": _present_critic(state),
        "script_iterations": _present_script_iterations(state),
        "provenance": _present_provenance(state),
        "assets": _present_assets(state),
        "readiness": _present_readiness(state),
        "raw_stage": enum_value(state.pipeline_stage),
        "state_revision": state.state_revision,
        "raw_state_json": state.to_json(indent=2),
    }
