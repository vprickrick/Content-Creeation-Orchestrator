"""
Production Context layer for Short-Form Content Orchestrator V1 (Phase 6A).

Structures the locked creative foundation, epistemic provenance inventory,
physical asset inventory, and reference mechanisms for downstream Script Mode.

Guarantees:
- Pure deterministic state transformation (zero LLM / model calls).
- Preserves the 4 Fact Status categories:
  REAL / SUPPLIED, CREATIVE PLACEHOLDER, REENACTMENT / HYPOTHETICAL, VERIFY BEFORE PUBLISHING.
- Never promotes placeholders or reenactments to verified facts.
- Preserves the 3 Asset Status categories:
  ASSET CONFIRMED, ASSET UNKNOWN, NEEDS CREATION.
- Feasibility of filming does NOT equal ASSET CONFIRMED (remains NEEDS CREATION).
- Fact Status and Asset Status remain strictly orthogonal.
- Reference transfer is mechanism-only (no transcripts, anchors, or source narratives).
- Sets script eligibility to DIRECTION SCRIPT (never premature READY TO SHOOT).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
    FactStatus,
    LockedCategory,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    RetrievedReference,
    ScriptStatus,
    SystemLockedState,
)


@dataclass
class ProductionContext:
    """
    Structured production context derived from the human-selected concept.
    Serves as the audited foundation for Script Generation.
    """
    selected_concept_id: str
    concept_name: str
    primary_category: LockedCategory
    objective: PsychologicalObjective
    factual_items: List[ProvenanceItem] = field(default_factory=list)
    creative_placeholders: List[ProvenanceItem] = field(default_factory=list)
    reenactments: List[ProvenanceItem] = field(default_factory=list)
    verify_before_publishing: List[ProvenanceItem] = field(default_factory=list)
    asset_confirmed: List[AssetItem] = field(default_factory=list)
    asset_unknown: List[AssetItem] = field(default_factory=list)
    needs_creation: List[AssetItem] = field(default_factory=list)
    unresolved_issues: List[str] = field(default_factory=list)
    critic_evaluation: Optional[Dict[str, Any]] = None
    script_eligibility: ScriptStatus = ScriptStatus.DIRECTION_SCRIPT
    publication_status: PublicationStatus = PublicationStatus.NOT_READY
    reference_mechanisms: List[str] = field(default_factory=list)

    @property
    def all_provenance_items(self) -> List[ProvenanceItem]:
        """Returns all provenance items combined."""
        return (
            self.factual_items
            + self.creative_placeholders
            + self.reenactments
            + self.verify_before_publishing
        )

    @property
    def all_asset_items(self) -> List[AssetItem]:
        """Returns all asset items combined."""
        return self.asset_confirmed + self.asset_unknown + self.needs_creation


# INVARIANT: Creator provenance metadata is descriptive input, not factual authority.
# An item may receive FactStatus.REAL_SUPPLIED ONLY when it is deterministically
# supported by authoritative orchestrator-held source state:
# - ContentBrief.product_facts
# - ContentBrief.known_story_facts
# - SystemLockedState.verified_product_facts
# - SystemLockedState.verified_story_facts


def normalize_text_for_comparison(text: str) -> str:
    """Normalizes text for deterministic comparison by lowercasing and stripping punctuation."""
    return re.sub(r"[^\w\s]", " ", text.lower()).strip()


def extract_substantive_tokens(text: str) -> List[str]:
    """Extracts non-stopword tokens from normalized text."""
    stop_words = {
        "the", "a", "an", "and", "or", "for", "during", "with", "this",
        "that", "our", "are", "was", "is", "in", "on", "at", "to", "of",
        "by", "from", "be", "it", "as", "we", "they", "them", "he", "she"
    }
    tokens = normalize_text_for_comparison(text).split()
    return [t for t in tokens if len(t) > 1 and t not in stop_words]


def is_supported_by_authority(claim: str, authoritative_facts: Sequence[str]) -> bool:
    """
    Checks whether a claim is deterministically supported by authoritative source state.

    Invariant:
    Creator provenance metadata is descriptive input, not factual authority.
    An item may receive FactStatus.REAL_SUPPLIED ONLY when it is deterministically
    supported by authoritative orchestrator-held source state:
    - ContentBrief.product_facts
    - ContentBrief.known_story_facts
    - SystemLockedState.verified_product_facts
    - SystemLockedState.verified_story_facts
    """
    if not claim or not authoritative_facts:
        return False

    norm_claim = normalize_text_for_comparison(claim)
    claim_tokens = extract_substantive_tokens(claim)
    if not claim_tokens:
        return False

    claim_token_set = set(claim_tokens)

    for fact in authoritative_facts:
        norm_fact = normalize_text_for_comparison(fact)
        if not norm_fact:
            continue

        # 1. Exact normalized match
        if norm_claim == norm_fact:
            return True

        # 2. Direct normalized substring match
        if norm_claim in norm_fact:
            return True

        fact_tokens = extract_substantive_tokens(fact)
        if not fact_tokens:
            continue

        fact_token_set = set(fact_tokens)

        # 3. Numeric fidelity: If claim contains digits/numbers, they MUST be present in fact
        claim_digits = {t for t in claim_tokens if any(c.isdigit() for c in t)}
        fact_digits = {t for t in fact_tokens if any(c.isdigit() for c in t)}
        if claim_digits and not claim_digits.issubset(fact_digits):
            continue

        # 4. Token subset: If all substantive tokens of claim appear in fact
        if claim_token_set.issubset(fact_token_set):
            return True

        # 5. High overlap: If >= 85% of claim tokens match fact and at most 1 unmatched token
        overlap = claim_token_set.intersection(fact_token_set)
        unmatched_claim = claim_token_set - fact_token_set
        if len(claim_token_set) >= 3 and len(overlap) >= len(claim_token_set) * 0.85:
            if len(unmatched_claim) <= 1:
                return True

    return False


def parse_provenance_notes(
    notes_text: str,
    brief: Optional[ContentBrief] = None,
    system_locked_state: Optional[SystemLockedState] = None,
) -> Dict[str, Any]:
    """
    Deterministically parses Creator concept provenance notes into 4 strict categories:
    - REAL_SUPPLIED
    - CREATIVE_PLACEHOLDER
    - REENACTMENT_HYPOTHETICAL
    - VERIFY_BEFORE_PUBLISHING

    AUTHORITATIVE REAL_SUPPLIED RULE:
    Creator provenance metadata is descriptive input, not factual authority.
    An item claimed by Creator as REAL_SUPPLIED receives FactStatus.REAL_SUPPLIED ONLY
    when supported by authoritative source state (ContentBrief or SystemLockedState).
    Unsupported claims strictly default to VERIFY_BEFORE_PUBLISHING and are logged as PROVENANCE_CONFLICT.
    Unsupported REAL_SUPPLIED is NEVER converted to REENACTMENT_HYPOTHETICAL based on keywords or content.
    """
    result: Dict[str, Any] = {
        "REAL_SUPPLIED": [],
        "CREATIVE_PLACEHOLDER": [],
        "REENACTMENT_HYPOTHETICAL": [],
        "VERIFY_BEFORE_PUBLISHING": [],
        "PROVENANCE_CONFLICTS": [],
    }

    # Collect authoritative sources
    authoritative_facts: List[str] = []
    if brief:
        authoritative_facts.extend(brief.product_facts)
        authoritative_facts.extend(brief.known_story_facts)
    if system_locked_state:
        for f in system_locked_state.verified_product_facts:
            if f not in authoritative_facts:
                authoritative_facts.append(f)
        for f in system_locked_state.verified_story_facts:
            if f not in authoritative_facts:
                authoritative_facts.append(f)

    if not notes_text or not notes_text.strip():
        # Fallback: populate supplied facts from authoritative state
        for f in authoritative_facts:
            result["REAL_SUPPLIED"].append(ProvenanceItem(claim=f, fact_status=FactStatus.REAL_SUPPLIED))
        return result

    # Section patterns
    sections = [
        ("REAL / SUPPLIED", FactStatus.REAL_SUPPLIED, "REAL_SUPPLIED"),
        ("REAL_SUPPLIED", FactStatus.REAL_SUPPLIED, "REAL_SUPPLIED"),
        ("CREATIVE PLACEHOLDERS", FactStatus.CREATIVE_PLACEHOLDER, "CREATIVE_PLACEHOLDER"),
        ("CREATIVE_PLACEHOLDER", FactStatus.CREATIVE_PLACEHOLDER, "CREATIVE_PLACEHOLDER"),
        ("REENACTMENTS / HYPOTHETICALS", FactStatus.REENACTMENT_HYPOTHETICAL, "REENACTMENT_HYPOTHETICAL"),
        ("REENACTMENTS", FactStatus.REENACTMENT_HYPOTHETICAL, "REENACTMENT_HYPOTHETICAL"),
        ("REENACTMENT", FactStatus.REENACTMENT_HYPOTHETICAL, "REENACTMENT_HYPOTHETICAL"),
        ("VERIFY BEFORE PUBLISHING", FactStatus.VERIFY_BEFORE_PUBLISHING, "VERIFY_BEFORE_PUBLISHING"),
        ("VERIFY_BEFORE_PUBLISHING", FactStatus.VERIFY_BEFORE_PUBLISHING, "VERIFY_BEFORE_PUBLISHING"),
    ]

    # Split lines and identify which header is active
    current_status: Optional[FactStatus] = None
    current_key: Optional[str] = None

    for line in notes_text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue

        # Check header match
        header_matched = False
        upper_line = line_clean.upper().rstrip(":")
        for header_str, status_enum, key in sections:
            if upper_line.endswith(header_str) or upper_line == header_str or upper_line.startswith(f"# {header_str}") or upper_line.startswith(f"## {header_str}"):
                current_status = status_enum
                current_key = key
                header_matched = True
                break

        if header_matched:
            continue

        # If we have an active status and a bullet or non-empty line
        if current_status and current_key:
            claim_text = line_clean
            if claim_text.startswith(("-", "*", "•")):
                claim_text = claim_text.lstrip("-*• ").strip()
            # Ignore empty or placeholder strings like "None"
            if claim_text and claim_text.lower() not in {"none", "none provided", "none specified"}:
                if current_key == "REAL_SUPPLIED":
                    # VERIFY AGAINST AUTHORITATIVE SOURCE STATE
                    if is_supported_by_authority(claim_text, authoritative_facts):
                        result["REAL_SUPPLIED"].append(
                            ProvenanceItem(claim=claim_text, fact_status=FactStatus.REAL_SUPPLIED)
                        )
                    else:
                        # Unsupported claim labeled REAL by Creator
                        # CRITICAL RULE: Unsupported REAL_SUPPLIED strictly defaults to VERIFY_BEFORE_PUBLISHING.
                        # It must NEVER be converted to REENACTMENT_HYPOTHETICAL based on keywords or content heuristics.
                        result["VERIFY_BEFORE_PUBLISHING"].append(
                            ProvenanceItem(
                                claim=claim_text,
                                fact_status=FactStatus.VERIFY_BEFORE_PUBLISHING,
                                notes="UNSUPPORTED_CREATOR_REAL: reclassified to VERIFY_BEFORE_PUBLISHING",
                            )
                        )
                        conflict_msg = (
                            f"PROVENANCE_CONFLICT: Creator claimed REAL_SUPPLIED for unsupported fact: "
                            f"'{claim_text}'. Reclassified to VERIFY_BEFORE_PUBLISHING."
                        )
                        result["PROVENANCE_CONFLICTS"].append(conflict_msg)
                else:
                    # Non-REAL categories: Preserved based on explicit section category
                    result[current_key].append(
                        ProvenanceItem(claim=claim_text, fact_status=current_status)
                    )

    # Ensure all authoritative facts from brief/locked state are represented in REAL_SUPPLIED
    for fact in authoritative_facts:
        if not any(is_supported_by_authority(item.claim, [fact]) for item in result["REAL_SUPPLIED"]):
            result["REAL_SUPPLIED"].append(
                ProvenanceItem(claim=fact, fact_status=FactStatus.REAL_SUPPLIED)
            )

    return result


def is_supported_by_available_assets(asset_name: str, available_assets: Sequence[str]) -> bool:
    """
    Checks whether an asset is deterministically supported by authoritative available assets.

    INVARIANT:
    Creator output may NOT establish ASSET_CONFIRMED.
    May be assigned ONLY when deterministically supported by authoritative user/source asset state:
    - ContentBrief.available_assets

    Do not conflate: physical object exists with: footage of object exists.
    Filmability is NOT asset confirmation.
    """
    if not asset_name or not available_assets:
        return False

    norm_target = normalize_text_for_comparison(asset_name)
    norm_target_stem = re.sub(r"\s*\.(mp4|mov|png|jpg|jpeg|wav|mp3|avi|mkv|gif)$", "", norm_target).strip()
    target_tokens = set(norm_target_stem.split())

    footage_tokens = {"shot", "footage", "video", "recording", "clip", "macro", "broll", "b-roll", "film", "audio", "graphic"}
    target_has_footage = any(t in footage_tokens for t in target_tokens)

    for auth in available_assets:
        norm_auth = normalize_text_for_comparison(auth)
        if not norm_auth:
            continue
        norm_auth_stem = re.sub(r"\s*\.(mp4|mov|png|jpg|jpeg|wav|mp3|avi|mkv|gif)$", "", norm_auth).strip()
        auth_tokens = set(norm_auth_stem.split())
        auth_has_footage = any(t in {"footage", "video", "recording", "clip", "mp4", "mov", "audio", "graphic"} for t in auth_tokens)

        # 1. Exact normalized match
        if norm_target == norm_auth or norm_target_stem == norm_auth_stem:
            return True

        # 2. Footage restriction:
        # If target asks for footage/shot/macro, but auth only says object exists/can be filmed, REJECT!
        if target_has_footage and not auth_has_footage:
            continue

        # 3. Object-level match:
        substantive_target = target_tokens - {"the", "a", "an", "on", "in", "at", "for", "can", "be", "bench", "kitchen"}
        substantive_auth = auth_tokens - {"the", "a", "an", "on", "in", "at", "for", "can", "be", "filmed"}
        if substantive_target and substantive_target.issubset(substantive_auth):
            return True

    return False


def parse_asset_inventory(
    assets_text: str,
    brief: Optional[ContentBrief] = None,
) -> Dict[str, Any]:
    """
    Deterministically parses Creator concept assets into 3 strict categories:
    - ASSET_CONFIRMED
    - ASSET_UNKNOWN
    - NEEDS_CREATION

    AUTHORITATIVE ASSET RULE:
    Creator output may NOT establish ASSET_CONFIRMED.
    An asset may receive ASSET_CONFIRMED ONLY when deterministically supported
    by authoritative user/source asset state (ContentBrief.available_assets).
    Unsupported Creator confirmations default conservatively to ASSET_UNKNOWN
    and record an ASSET_STATUS_CONFLICT.
    NEEDS_CREATION may be assigned by Creator as a production requirement.
    """
    result: Dict[str, Any] = {
        "ASSET_CONFIRMED": [],
        "ASSET_UNKNOWN": [],
        "NEEDS_CREATION": [],
        "ASSET_CONFLICTS": [],
    }

    available_assets = list(brief.available_assets) if brief else []

    if not assets_text or not assets_text.strip():
        if brief:
            for a in brief.available_assets:
                result["ASSET_CONFIRMED"].append(AssetItem(asset_name=a, asset_status=AssetStatus.ASSET_CONFIRMED))
            for a in brief.unknown_assets:
                result["ASSET_UNKNOWN"].append(AssetItem(asset_name=a, asset_status=AssetStatus.ASSET_UNKNOWN))
        return result

    # Scan for explicit status markers
    for line in assets_text.splitlines():
        line_clean = line.strip().lstrip("-*• ").strip()
        if not line_clean:
            continue

        upper = line_clean.upper()
        if "ASSET CONFIRMED" in upper or "ASSET_CONFIRMED" in upper:
            # Extract description after colon/dash
            parts = re.split(r"ASSET[\s_]CONFIRMED\s*[:\-–—]?\s*", line_clean, flags=re.IGNORECASE)
            desc = parts[1].strip() if len(parts) > 1 and parts[1].strip() else line_clean

            # VERIFY AGAINST AUTHORITATIVE SOURCE ASSET STATE
            if is_supported_by_available_assets(desc, available_assets):
                result["ASSET_CONFIRMED"].append(
                    AssetItem(asset_name=desc, asset_status=AssetStatus.ASSET_CONFIRMED)
                )
            else:
                # Unsupported Creator confirmation: conservative default to ASSET_UNKNOWN
                result["ASSET_UNKNOWN"].append(
                    AssetItem(
                        asset_name=desc,
                        asset_status=AssetStatus.ASSET_UNKNOWN,
                        description="UNSUPPORTED_CREATOR_CONFIRMATION: reclassified to ASSET_UNKNOWN",
                    )
                )
                conflict_msg = (
                    f"ASSET_STATUS_CONFLICT: Creator claimed ASSET_CONFIRMED without authoritative asset support: "
                    f"'{desc}'. Reclassified to ASSET_UNKNOWN."
                )
                result["ASSET_CONFLICTS"].append(conflict_msg)

        elif "ASSET UNKNOWN" in upper or "ASSET_UNKNOWN" in upper:
            parts = re.split(r"ASSET[\s_]UNKNOWN\s*[:\-–—]?\s*", line_clean, flags=re.IGNORECASE)
            desc = parts[1].strip() if len(parts) > 1 and parts[1].strip() else line_clean
            result["ASSET_UNKNOWN"].append(
                AssetItem(asset_name=desc, asset_status=AssetStatus.ASSET_UNKNOWN)
            )

        elif "NEEDS CREATION" in upper or "NEEDS_CREATION" in upper:
            parts = re.split(r"NEEDS[\s_]CREATION\s*[:\-–—]?\s*", line_clean, flags=re.IGNORECASE)
            desc = parts[1].strip() if len(parts) > 1 and parts[1].strip() else line_clean
            result["NEEDS_CREATION"].append(
                AssetItem(asset_name=desc, asset_status=AssetStatus.NEEDS_CREATION)
            )

        else:
            # If no status tag, default unconfirmed concept asset to NEEDS_CREATION
            if line_clean.lower() not in {"none", "none specified", "required assets:"}:
                result["NEEDS_CREATION"].append(
                    AssetItem(asset_name=line_clean, asset_status=AssetStatus.NEEDS_CREATION)
                )

    return result


def build_production_context(
    concept: Dict[str, Any],
    critic_evaluation: Optional[Dict[str, Any]] = None,
    brief: Optional[ContentBrief] = None,
    references: Optional[Sequence[RetrievedReference]] = None,
    critic_eval: Optional[Dict[str, Any]] = None,
    system_locked_state: Optional[SystemLockedState] = None,
) -> ProductionContext:
    """
    Assembles the complete ProductionContext from a selected Creator concept,
    associated Critic evaluation, intake brief, and verified reference mechanisms.

    Contract:
    - Never uses an LLM.
    - Truth status and Asset status are evaluated independently.
    - Script eligibility defaults to DIRECTION_SCRIPT (allows placeholders and filming tasks).
    - Preserves mechanism-only references.
    """
    if critic_evaluation is None and critic_eval is not None:
        critic_evaluation = critic_eval
    concept_id = concept.get("concept_id", "unknown_concept")
    concept_name = concept.get("concept_name", "Untitled Concept")

    # Category and Objective
    primary_category = brief.locked_category if brief else LockedCategory.UNLOCKED
    objective = brief.locked_objective if brief else PsychologicalObjective.UNLOCKED
    if system_locked_state:
        if system_locked_state.locked_category != LockedCategory.UNLOCKED:
            primary_category = system_locked_state.locked_category
        if system_locked_state.locked_objective != PsychologicalObjective.UNLOCKED:
            objective = system_locked_state.locked_objective

    # Provenance Inventory
    prov_text = concept.get("provenance_notes", "")
    parsed_prov = parse_provenance_notes(
        prov_text,
        brief=brief,
        system_locked_state=system_locked_state,
    )

    # Asset Inventory
    assets_text = concept.get("assets", "")
    parsed_assets = parse_asset_inventory(assets_text, brief=brief)

    # Unresolved issues tracking
    unresolved_issues: List[str] = []

    # 1. Provenance conflicts
    for conflict in parsed_prov.get("PROVENANCE_CONFLICTS", []):
        if conflict not in unresolved_issues:
            unresolved_issues.append(conflict)

    # 2. Asset conflicts
    for conflict in parsed_assets.get("ASSET_CONFLICTS", []):
        if conflict not in unresolved_issues:
            unresolved_issues.append(conflict)

    # 3. Unverified claims
    for item in parsed_prov.get("VERIFY_BEFORE_PUBLISHING", []):
        issue_str = f"UNVERIFIED_CLAIM: {item.claim}"
        if issue_str not in unresolved_issues:
            unresolved_issues.append(issue_str)

    # 4. Critic reservations
    if critic_evaluation:
        issues = critic_evaluation.get("structural_issues", [])
        if isinstance(issues, list):
            for issue in issues:
                if isinstance(issue, str) and issue.strip():
                    unresolved_issues.append(f"CRITIC_ISSUE: {issue.strip()}")

    # Reference Mechanisms (Mechanism-only, no transcripts)
    ref_mechanisms: List[str] = []
    if references:
        for r in references:
            ref_mechanisms.append(f"[{r.reference_id}] {r.authoritative_abstract_mechanism}")

    return ProductionContext(
        selected_concept_id=concept_id,
        concept_name=concept_name,
        primary_category=primary_category,
        objective=objective,
        factual_items=parsed_prov.get("REAL_SUPPLIED", []),
        creative_placeholders=parsed_prov.get("CREATIVE_PLACEHOLDER", []),
        reenactments=parsed_prov.get("REENACTMENT_HYPOTHETICAL", []),
        verify_before_publishing=parsed_prov.get("VERIFY_BEFORE_PUBLISHING", []),
        asset_confirmed=parsed_assets["ASSET_CONFIRMED"],
        asset_unknown=parsed_assets["ASSET_UNKNOWN"],
        needs_creation=parsed_assets["NEEDS_CREATION"],
        unresolved_issues=unresolved_issues,
        critic_evaluation=critic_evaluation,
        script_eligibility=ScriptStatus.DIRECTION_SCRIPT,
        publication_status=PublicationStatus.NOT_READY,
        reference_mechanisms=ref_mechanisms,
    )
