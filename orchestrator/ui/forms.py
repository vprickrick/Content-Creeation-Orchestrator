"""Server-side parsing and validation for the human-friendly brief form."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

from orchestrator.brief_normalizer import normalize_content_brief
from orchestrator.models import CreativeDirection, IdeationMode

from .provider_profiles import PROFILES


LIST_FIELDS = (
    "product_facts",
    "known_story_facts",
    "available_assets",
    "unknown_assets",
    "constraints",
    "must_preserve",
    "must_avoid",
)
TEXT_FIELDS = (
    "brand", "product", "business_goal", "audience", "platform",
    "desired_length", "tone", "language", "cta", "other_notes",
    "core_idea", "desired_hook", "desired_ending",
)
CONTROL_FIELDS = {"csrf_token", "submission_id", "ideation_mode", "requested_category", "provider_profile"}
ALLOWED_FIELDS = set(LIST_FIELDS) | set(TEXT_FIELDS) | CONTROL_FIELDS


@dataclass
class ParsedNewContent:
    brief: Dict[str, Any]
    direction: CreativeDirection
    provider_profile: str
    display: Dict[str, Any]


def _getlist(form: Any, name: str) -> List[str]:
    values: Sequence[Any]
    if hasattr(form, "getlist"):
        values = form.getlist(name)
    else:
        raw = form.get(name, [])
        values = raw if isinstance(raw, (list, tuple)) else [raw]
    return [str(item).strip() for item in values if str(item).strip()]


def form_values(form: Mapping[str, Any]) -> Dict[str, Any]:
    values = {name: str(form.get(name, "")) for name in TEXT_FIELDS}
    values.update({name: _getlist(form, name) for name in LIST_FIELDS})
    values["ideation_mode"] = str(form.get("ideation_mode", "OPEN")).upper()
    values["requested_category"] = str(form.get("requested_category", "AUTO")).upper()
    values["provider_profile"] = str(form.get("provider_profile", "" )).lower()
    return values


def parse_new_content(form: Any) -> ParsedNewContent:
    unexpected = sorted(set(form.keys()) - ALLOWED_FIELDS)
    if unexpected:
        raise ValueError("Unexpected form field submitted.")

    values = form_values(form)
    mode = values["ideation_mode"]
    category = values["requested_category"]
    profile = values["provider_profile"]
    if mode not in {"OPEN", "DIRECTED"}:
        raise ValueError("Choose OPEN or DIRECTED.")
    if category not in {"AUTO", "A", "B", "C"}:
        raise ValueError("Choose AUTO, A, B, or C.")
    if profile not in PROFILES:
        raise ValueError("Choose a valid model profile.")

    brief_input = {name: values[name] for name in TEXT_FIELDS if name not in {"core_idea", "desired_hook", "desired_ending"}}
    brief_input.update({name: values[name] for name in LIST_FIELDS if name not in {"must_preserve", "must_avoid"}})
    brief_input["requested_category"] = category
    brief = normalize_content_brief(brief_input)
    direction = CreativeDirection(
        ideation_mode=IdeationMode(mode),
        core_idea=values["core_idea"] or None,
        must_preserve=values["must_preserve"],
        desired_hook=values["desired_hook"] or None,
        desired_ending=values["desired_ending"] or None,
        must_avoid=values["must_avoid"],
    )
    return ParsedNewContent(
        brief=brief.__dict__.copy(),
        direction=direction,
        provider_profile=profile,
        display=values,
    )
