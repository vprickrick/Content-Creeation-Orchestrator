"""
Brief Normalization layer for Short-Form Content Orchestrator V1.

Normalizes raw user inputs (dict, JSON string, or partial ContentBrief) into
a fully validated, deterministic ContentBrief across all 21 approved fields.

Guarantees:
- Deterministic output.
- UNKNOWN values preserved (never injects synthetic demographic or audience guesses).
- No inference of facts, assets, or target audiences.
- Explicit Category A/B/C preserved; AUTO remains UNLOCKED.
- Separation of product facts, known story facts, available assets, and unknown assets.
- Complete 21-field schema compliance.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union

from orchestrator.models import (
    ContentBrief,
    CreativeDirection,
    CreativeFreedom,
    IdeationMode,
    LockedCategory,
    PsychologicalObjective,
    RequestedCategory,
)

# Text fields where missing/blank values must remain "UNKNOWN"
_UNKNOWN_TEXT_FIELDS = {
    "business_goal",
    "audience",
    "platform",
    "desired_length",
    "tone",
    "cta",
    "other_notes",
}

# List fields that must default to empty list [] if unspecified
_LIST_FIELDS = {
    "product_facts",
    "known_story_facts",
    "available_assets",
    "unknown_assets",
    "constraints",
    "user_references",
    "production_limitations",
}


def _normalize_string_field(value: Any, default: str = "UNKNOWN") -> str:
    """Normalizes string value, falling back to default if None or blank."""
    if value is None:
        return default
    val_str = str(value).strip()
    return val_str if val_str else default


def _normalize_list_field(value: Any) -> List[str]:
    """
    Normalizes list of strings without inferring or fabricating details.
    Converts single non-empty strings into 1-element lists.
    Strips whitespace and removes empty items.
    """
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result: List[str] = []
        for item in value:
            if item is not None:
                item_str = str(item).strip()
                if item_str:
                    result.append(item_str)
        return result
    return []


def _normalize_requested_category(value: Any) -> RequestedCategory:
    """Normalizes requested category input to RequestedCategory enum."""
    if value is None:
        return RequestedCategory.AUTO
    if isinstance(value, RequestedCategory):
        return value
    val_str = str(value).strip().upper()
    if val_str.startswith("CATEGORY "):
        val_str = val_str[len("CATEGORY "):].strip()
    if val_str in {"A", "CAT_A", "REACH", "ATTENTION"}:
        return RequestedCategory.A
    if val_str in {"B", "CAT_B", "STORY", "ATTACHMENT"}:
        return RequestedCategory.B
    if val_str in {"C", "CAT_C", "PROOF", "TRUST"}:
        return RequestedCategory.C
    if val_str in {"AUTO", "UNLOCKED", "ANY", ""}:
        return RequestedCategory.AUTO
    raise ValueError(f"Invalid requested category: '{value}'. Expected A, B, C, or AUTO.")


def _normalize_locked_category(value: Any, requested_cat: RequestedCategory) -> LockedCategory:
    """
    Normalizes locked category.
    Rule: AUTO remains UNLOCKED. Requested category does NOT automatically lock
    unless explicitly locked by user/intake.
    """
    if value is None:
        return LockedCategory.UNLOCKED
    if isinstance(value, LockedCategory):
        return value
    val_str = str(value).strip().upper()
    if val_str.startswith("CATEGORY "):
        val_str = val_str[len("CATEGORY "):].strip()
    if val_str == "A":
        return LockedCategory.A
    if val_str == "B":
        return LockedCategory.B
    if val_str == "C":
        return LockedCategory.C
    if val_str in {"UNLOCKED", "NONE", "AUTO", ""}:
        return LockedCategory.UNLOCKED
    raise ValueError(f"Invalid locked category: '{value}'. Expected A, B, C, or UNLOCKED.")


def _normalize_locked_objective(value: Any) -> PsychologicalObjective:
    """Normalizes locked psychological objective enum."""
    if value is None:
        return PsychologicalObjective.UNLOCKED
    if isinstance(value, PsychologicalObjective):
        return value
    val_str = str(value).strip().upper()
    if val_str in {"ATTENTION", "REACH"}:
        return PsychologicalObjective.ATTENTION
    if val_str in {"ATTACHMENT", "STORY", "BRAND"}:
        return PsychologicalObjective.ATTACHMENT
    if val_str in {"TRUST", "PROOF", "SPECIFICITY"}:
        return PsychologicalObjective.TRUST
    if val_str in {"UNLOCKED", "NONE", "AUTO", ""}:
        return PsychologicalObjective.UNLOCKED
    raise ValueError(f"Invalid locked objective: '{value}'. Expected ATTENTION, ATTACHMENT, TRUST, or UNLOCKED.")


def _normalize_creative_freedom(value: Any) -> CreativeFreedom:
    """Normalizes creative freedom level enum."""
    if value is None:
        return CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED
    if isinstance(value, CreativeFreedom):
        return value
    val_str = str(value).strip().upper()
    if val_str in {"FACTUAL_ONLY", "FACTUAL", "STRICT"}:
        return CreativeFreedom.FACTUAL_ONLY
    if val_str in {"CONCEPT_PLACEHOLDERS_ALLOWED", "PLACEHOLDERS", "DEFAULT"}:
        return CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED
    if val_str in {"FICTIONAL_STORYTELLING_ALLOWED", "FICTIONAL", "MAXIMUM"}:
        return CreativeFreedom.FICTIONAL_STORYTELLING_ALLOWED
    raise ValueError(
        f"Invalid creative freedom: '{value}'. Expected FACTUAL_ONLY, "
        "CONCEPT_PLACEHOLDERS_ALLOWED, or FICTIONAL_STORYTELLING_ALLOWED."
    )


def normalize_content_brief(raw_input: Union[Dict[str, Any], ContentBrief, str]) -> ContentBrief:
    """
    Deterministically normalizes raw input into a validated ContentBrief.

    Input types supported:
    - ContentBrief: returns a clean validated copy.
    - dict: processes all fields with strict defaulting and validation.
    - JSON str: deserializes and processes.

    Validation Rules:
    - brand and product are required (cannot be blank).
    - Unspecified text fields are strictly set to "UNKNOWN".
    - No synthetic inferences (demographics, facts, assets, platforms are never assumed).
    - Requested category A/B/C is preserved; AUTO leaves locked_category UNLOCKED.
    - All 21 fields of ContentBrief are preserved.
    """
    if isinstance(raw_input, ContentBrief):
        # Already a ContentBrief instance, reconstruct to ensure normalized lists and enums
        data = {
            "brand": raw_input.brand,
            "product": raw_input.product,
            "business_goal": raw_input.business_goal,
            "requested_category": raw_input.requested_category,
            "locked_category": raw_input.locked_category,
            "locked_objective": raw_input.locked_objective,
            "audience": raw_input.audience,
            "platform": raw_input.platform,
            "desired_length": raw_input.desired_length,
            "tone": raw_input.tone,
            "product_facts": list(raw_input.product_facts),
            "known_story_facts": list(raw_input.known_story_facts),
            "available_assets": list(raw_input.available_assets),
            "unknown_assets": list(raw_input.unknown_assets),
            "creative_freedom": raw_input.creative_freedom,
            "constraints": list(raw_input.constraints),
            "cta": raw_input.cta,
            "user_references": list(raw_input.user_references),
            "production_limitations": list(raw_input.production_limitations),
            "language": raw_input.language,
            "other_notes": raw_input.other_notes,
        }
    elif isinstance(raw_input, str):
        try:
            data = json.loads(raw_input)
        except Exception as e:
            raise ValueError(f"Failed to parse JSON string for ContentBrief: {e}") from e
        if not isinstance(data, dict):
            raise ValueError("Parsed JSON content brief must be a dictionary.")
    elif isinstance(raw_input, dict):
        data = dict(raw_input)
    else:
        raise TypeError(f"Unsupported brief input type: {type(raw_input).__name__}")

    # Brand and Product validation (Required fields)
    brand_raw = data.get("brand") or data.get("brand_name")
    if not brand_raw or not str(brand_raw).strip():
        raise ValueError("ContentBrief validation failed: 'brand' is required and cannot be blank.")
    brand = str(brand_raw).strip()

    product_raw = data.get("product") or data.get("product_name")
    if not product_raw or not str(product_raw).strip():
        raise ValueError("ContentBrief validation failed: 'product' is required and cannot be blank.")
    product = str(product_raw).strip()

    # Enums
    req_cat = _normalize_requested_category(data.get("requested_category"))
    locked_cat = _normalize_locked_category(data.get("locked_category"), req_cat)
    locked_obj = _normalize_locked_objective(data.get("locked_objective"))
    creative_freedom = _normalize_creative_freedom(data.get("creative_freedom"))

    # Text fields: strictly UNKNOWN if missing/empty (No inference allowed)
    business_goal = _normalize_string_field(data.get("business_goal"), default="UNKNOWN")
    audience = _normalize_string_field(data.get("audience"), default="UNKNOWN")
    platform = _normalize_string_field(data.get("platform"), default="UNKNOWN")
    desired_length = _normalize_string_field(data.get("desired_length"), default="UNKNOWN")
    tone = _normalize_string_field(data.get("tone"), default="UNKNOWN")
    cta = _normalize_string_field(data.get("cta"), default="UNKNOWN")
    language = _normalize_string_field(data.get("language"), default="en")
    other_notes = _normalize_string_field(data.get("other_notes"), default="UNKNOWN")

    # List fields: strictly empty list if missing/empty (No inference allowed)
    product_facts = _normalize_list_field(data.get("product_facts"))
    known_story_facts = _normalize_list_field(data.get("known_story_facts"))
    available_assets = _normalize_list_field(data.get("available_assets"))
    unknown_assets = _normalize_list_field(data.get("unknown_assets"))
    constraints = _normalize_list_field(data.get("constraints"))
    user_references = _normalize_list_field(data.get("user_references"))
    production_limitations = _normalize_list_field(data.get("production_limitations"))

    return ContentBrief(
        brand=brand,
        product=product,
        business_goal=business_goal,
        requested_category=req_cat,
        locked_category=locked_cat,
        locked_objective=locked_obj,
        audience=audience,
        platform=platform,
        desired_length=desired_length,
        tone=tone,
        product_facts=product_facts,
        known_story_facts=known_story_facts,
        available_assets=available_assets,
        unknown_assets=unknown_assets,
        creative_freedom=creative_freedom,
        constraints=constraints,
        cta=cta,
        user_references=user_references,
        production_limitations=production_limitations,
        language=language,
        other_notes=other_notes,
    )


def extract_creative_direction(raw_input: Union[str, Dict[str, Any], ContentBrief, Any]) -> CreativeDirection:
    """
    Extracts and validates CreativeDirection from raw brief input (dict, JSON string, or brief).
    Defaults to IdeationMode.OPEN if fields are absent.
    Fails closed if DIRECTED is declared without a core_idea.
    """
    if isinstance(raw_input, CreativeDirection):
        return raw_input

    data: Dict[str, Any] = {}
    if isinstance(raw_input, str):
        try:
            parsed = json.loads(raw_input)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}
    elif isinstance(raw_input, dict):
        data = dict(raw_input)
    elif hasattr(raw_input, "__dict__"):
        data = getattr(raw_input, "__dict__", {})

    ideation_mode = data.get("ideation_mode", "OPEN")
    core_idea = data.get("core_idea")
    must_preserve = data.get("must_preserve", [])
    desired_hook = data.get("desired_hook")
    desired_ending = data.get("desired_ending")
    must_avoid = data.get("must_avoid", [])

    return CreativeDirection(
        ideation_mode=ideation_mode,
        core_idea=core_idea,
        must_preserve=must_preserve,
        desired_hook=desired_hook,
        desired_ending=desired_ending,
        must_avoid=must_avoid,
    )
