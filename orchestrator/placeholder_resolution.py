"""
Placeholder Resolution & Readiness Gating layer for Short-Form Content Orchestrator V1 (Phase 6B).

Implements deterministic placeholder resolution and the READY_TO_SHOOT gate:
- Tracks all placeholders, unverified claims, and provenance items.
- Classifies deterministic resolution actions:
  1. REPLACE_WITH_VERIFIED_DETAIL
  2. FRAME_AS_REENACTMENT
  3. TEST_OR_MEASURE
  4. REMOVE
  5. REWRITE_TO_AVOID_EXACT_CLAIM
  6. UNRESOLVED
- Evaluates the 7 strict READY_TO_SHOOT gate conditions.
- Preserves PublicationStatus.NOT_READY throughout Phase 6B.
- Feasibility / NEEDS_CREATION assets do NOT block READY_TO_SHOOT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
    FactStatus,
    ProvenanceItem,
    PublicationStatus,
    ReadinessMatrix,
    ScriptStatus,
    SelectedConceptState,
)
from orchestrator.production_context import (
    is_supported_by_authority,
    normalize_text_for_comparison,
)


class ResolutionAction(str, Enum):
    REPLACE_WITH_VERIFIED_DETAIL = "REPLACE_WITH_VERIFIED_DETAIL"
    FRAME_AS_REENACTMENT = "FRAME_AS_REENACTMENT"
    TEST_OR_MEASURE = "TEST_OR_MEASURE"
    REMOVE = "REMOVE"
    REWRITE_TO_AVOID_EXACT_CLAIM = "REWRITE_TO_AVOID_EXACT_CLAIM"
    UNRESOLVED = "UNRESOLVED"


@dataclass
class PlaceholderResolutionItem:
    """
    Tracks the lifecycle and deterministic resolution of an unverified item or placeholder.
    """
    item: str
    original_status: str
    final_status: str
    resolution_action: ResolutionAction
    remaining_requirement: str = ""
    is_resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item": self.item,
            "original_status": self.original_status,
            "final_status": self.final_status,
            "resolution_action": self.resolution_action.value,
            "remaining_requirement": self.remaining_requirement,
            "is_resolved": self.is_resolved,
        }


def check_text_contains_claim(text: str, claim: str) -> bool:
    """
    Checks whether a substantive portion of a claim appears in text.
    Uses normalized comparison and substantive token overlap.
    """
    if not text or not claim:
        return False

    norm_text = normalize_text_for_comparison(text)
    norm_claim = normalize_text_for_comparison(claim)

    if norm_claim in norm_text:
        return True

    # Numeric precision: if claim has digits, they must appear in text
    claim_digits = re.findall(r"\b\d+\b", norm_claim)
    if claim_digits:
        for d in claim_digits:
            if d not in norm_text:
                return False
        # If numbers match, check if substantive words also appear
        substantive = [w for w in norm_claim.split() if w not in {"the", "a", "an", "of", "in", "for", "with", "we", "our"} and not w.isdigit()]
        if substantive and any(w in norm_text for w in substantive):
            return True

    # Check causation overlap: causation indicator + substantive subject term from claim
    causation_terms = {"cause", "caused", "reason", "triggered", "contributor"}
    claim_tokens = [
        w for w in norm_claim.split()
        if len(w) >= 4 and w not in {"that", "this", "with", "from", "were", "have", "been", "sole", "only", "made"}
    ]
    claim_causation = [w for w in claim_tokens if w in causation_terms]
    claim_subjects = [w for w in claim_tokens if w not in causation_terms]
    if claim_causation and claim_subjects:
        if any(w in norm_text for w in claim_causation) and any(w in norm_text for w in claim_subjects):
            return True

    return False


def is_claim_reframed_or_disclaimed(script_text: str, claim: str) -> bool:
    """
    Checks if a sensitive claim (e.g. causation or fake quote) is explicitly
    disclaimed, framed as investigation/hypothesis, or labeled non-factual.
    """
    if not script_text or not claim:
        return False

    norm_script = normalize_text_for_comparison(script_text)
    norm_claim = normalize_text_for_comparison(claim)

    is_causation = any(k in norm_claim for k in ["cause", "caused", "reason", "triggered", "contributor", "sole"])
    is_quote = any(k in norm_claim for k in ["comment", "quote", "complaint"])

    if is_causation:
        # Affirmative unverified causation patterns override disclaimers
        affirmative_pattern = re.compile(
            r"\b(?:was the reason|was the cause|was the sole cause|definitely caused|is what caused)\b"
        )
        if affirmative_pattern.search(norm_script):
            return False

        # Qualifiers framing causation as open investigation or explicitly disclaiming proof
        qualifiers = [
            "do not claim",
            "did not claim",
            "not claim",
            "investigated as possible",
            "possible contributor",
            "not proven",
            "not confirmed",
            "explored",
            "wasn t proven",
            "was not proven",
        ]
        if any(w in norm_script for w in qualifiers):
            return True
        return False

    elif is_quote:
        # Quote disclaimer applies strictly to quote/comment claims
        quote_disclaimers = [
            "not a real customer quote",
            "isn t a real customer quote",
            "is not a real customer quote",
            "reenacted customer comment",
            "reenacted comment",
            "dramatized comment",
            "reenacted",
            "dramatized",
            "hypothetical",
        ]
        if any(w in norm_script for w in quote_disclaimers):
            return True
        return False

    return False


def resolve_placeholders(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    script_text: str,
    script_provenance: Optional[Sequence[ProvenanceItem]] = None,
    unresolved_issues: Optional[Sequence[str]] = None,
) -> List[PlaceholderResolutionItem]:
    """
    Deterministically evaluates each placeholder, unverified claim, and provenance item
    to determine its resolution action and readiness status.

    Resolution Actions:
    - REPLACE_WITH_VERIFIED_DETAIL: matches authoritative facts from brief/locked state.
    - FRAME_AS_REENACTMENT: explicitly framed as dramatized/hypothetical on screen.
    - TEST_OR_MEASURE: requires physical verification before asserting.
    - REMOVE: omitted entirely from script spoken/on-screen text.
    - REWRITE_TO_AVOID_EXACT_CLAIM: reframed so exact factual assertion is avoided.
    - UNRESOLVED: asserted in copy without verification or framing.
    """
    resolutions: List[PlaceholderResolutionItem] = []
    seen_items: set[str] = set()

    # Collect authoritative facts
    authoritative_facts = list(brief.product_facts) + list(brief.known_story_facts)

    # 1. Inspect placeholders declared in SelectedConceptState
    candidate_items: List[Tuple[str, str]] = []
    for p in selected_concept.placeholders:
        if p and p.lower() not in {"none", "none specified", "none provided"}:
            candidate_items.append((p, FactStatus.CREATIVE_PLACEHOLDER.value))

    # 2. Inspect provenance items from SelectedConceptState
    for p_item in selected_concept.provenance:
        if p_item.claim and p_item.claim.strip():
            candidate_items.append((p_item.claim, p_item.fact_status.value))

    # 3. Inspect script provenance items if provided
    if script_provenance:
        for p_item in script_provenance:
            if p_item.claim and p_item.claim.strip():
                candidate_items.append((p_item.claim, p_item.fact_status.value))

    # 4. Inspect unresolved issues / provenance conflicts
    if unresolved_issues:
        for issue in unresolved_issues:
            if "PROVENANCE_CONFLICT" in issue or "UNVERIFIED_CLAIM" in issue:
                m = re.search(r"'(.*?)'", issue)
                if m:
                    candidate_items.append((m.group(1), FactStatus.VERIFY_BEFORE_PUBLISHING.value))

    # 5. Inspect script text for factual claims or metrics introduced in copy
    if script_text:
        # Match metrics like '47 recipes', '47 batches', etc.
        metric_matches = re.findall(
            r"\b(\d+)\s+(recipes|batches|formulations|tests|trials|variations)\b",
            script_text,
            re.IGNORECASE,
        )
        for num_str, noun in metric_matches:
            claim_cand = f"{num_str} {noun}"
            if not is_supported_by_authority(claim_cand, authoritative_facts):
                candidate_items.append((claim_cand, FactStatus.VERIFY_BEFORE_PUBLISHING.value))

        # Check for unverified affirmative causation claims asserted in copy
        causation_sentences = re.findall(
            r"([^.!?\n]*\b(?:was the reason|was the cause|was the sole cause|definitely caused|is what caused)\b[^.!?\n]*)",
            script_text,
            re.IGNORECASE,
        )
        for sentence in causation_sentences:
            claim_cand = sentence.strip()
            if claim_cand and not is_supported_by_authority(claim_cand, authoritative_facts):
                candidate_items.append((claim_cand, FactStatus.VERIFY_BEFORE_PUBLISHING.value))

    # Evaluate each unique candidate item
    for item_text, orig_status in candidate_items:
        clean_text = item_text.strip()
        if not clean_text or clean_text in seen_items:
            continue
        seen_items.add(clean_text)

        # Rule 1: REPLACE_WITH_VERIFIED_DETAIL
        if is_supported_by_authority(clean_text, authoritative_facts):
            resolutions.append(
                PlaceholderResolutionItem(
                    item=clean_text,
                    original_status=orig_status,
                    final_status=FactStatus.REAL_SUPPLIED.value,
                    resolution_action=ResolutionAction.REPLACE_WITH_VERIFIED_DETAIL,
                    remaining_requirement="",
                    is_resolved=True,
                )
            )
            continue

        # Rule 2: FRAME_AS_REENACTMENT
        # If it was tagged REENACTMENT_HYPOTHETICAL or is clearly framed in script as reenacted
        if orig_status == FactStatus.REENACTMENT_HYPOTHETICAL.value or "reenact" in clean_text.lower() or "comment" in clean_text.lower():
            if is_claim_reframed_or_disclaimed(script_text, clean_text) or "reenact" in normalize_text_for_comparison(script_text):
                resolutions.append(
                    PlaceholderResolutionItem(
                        item=clean_text,
                        original_status=orig_status,
                        final_status=FactStatus.REENACTMENT_HYPOTHETICAL.value,
                        resolution_action=ResolutionAction.FRAME_AS_REENACTMENT,
                        remaining_requirement="Maintain explicit dramatization framing on screen.",
                        is_resolved=True,
                    )
                )
                continue

        # Rule 3: REWRITE_TO_AVOID_EXACT_CLAIM
        # Check if the claim was reframed or qualified (e.g. causation explored rather than claimed)
        if is_claim_reframed_or_disclaimed(script_text, clean_text):
            resolutions.append(
                PlaceholderResolutionItem(
                    item=clean_text,
                    original_status=orig_status,
                    final_status="REFRAMED_HYPOTHESIS",
                    resolution_action=ResolutionAction.REWRITE_TO_AVOID_EXACT_CLAIM,
                    remaining_requirement="",
                    is_resolved=True,
                )
            )
            continue

        # Rule 4: REMOVE
        # Check if the claim does NOT appear in the script spoken/on-screen text at all
        if not check_text_contains_claim(script_text, clean_text):
            resolutions.append(
                PlaceholderResolutionItem(
                    item=clean_text,
                    original_status=orig_status,
                    final_status="REMOVED_FROM_SCRIPT",
                    resolution_action=ResolutionAction.REMOVE,
                    remaining_requirement="",
                    is_resolved=True,
                )
            )
            continue

        # Rule 5: TEST_OR_MEASURE
        if "test" in clean_text.lower() or "measure" in clean_text.lower() or "blood glucose" in clean_text.lower():
            resolutions.append(
                PlaceholderResolutionItem(
                    item=clean_text,
                    original_status=orig_status,
                    final_status=FactStatus.VERIFY_BEFORE_PUBLISHING.value,
                    resolution_action=ResolutionAction.TEST_OR_MEASURE,
                    remaining_requirement="Physical measurement / laboratory test required before publication.",
                    is_resolved=False,
                )
            )
            continue

        # Rule 6: UNRESOLVED
        # If it appears in script text and is NOT supported, reframed, or removed
        resolutions.append(
            PlaceholderResolutionItem(
                item=clean_text,
                original_status=orig_status,
                final_status=FactStatus.VERIFY_BEFORE_PUBLISHING.value,
                resolution_action=ResolutionAction.UNRESOLVED,
                remaining_requirement=f"Unverified claim asserted in script: '{clean_text}'. Must verify or remove.",
                is_resolved=False,
            )
        )

    return resolutions


def is_asset_materially_required(
    asset_name: str,
    asset_desc: str,
    script_text: str,
) -> bool:
    """
    Checks if an ASSET_UNKNOWN item is materially required for execution.
    An asset is considered optional if it is explicitly labeled '(optional)' or 'optional:'
    or does not appear as an execution requirement in the script.
    """
    norm_name = normalize_text_for_comparison(asset_name)
    norm_desc = normalize_text_for_comparison(asset_desc)

    if "optional" in norm_name or "optional" in norm_desc:
        return False

    return True


def check_asset_has_explicit_fallback(
    asset_name: str,
    asset_desc: str,
    script_text: str,
    asset_items: Sequence[AssetItem],
) -> bool:
    """
    Checks if an ASSET_UNKNOWN item has an explicit viable production fallback
    already specified in the asset plan or script text.

    Orchestrator does NOT invent the fallback; it must already exist explicitly in:
    - Creator script;
    - asset plan;
    - production context;
    - user instruction.
    """
    norm_name = normalize_text_for_comparison(asset_name)
    norm_desc = normalize_text_for_comparison(asset_desc)
    norm_script = normalize_text_for_comparison(script_text)

    fallback_indicators = [
        "if unavailable",
        "if not available",
        "if missing",
        "if no footage",
        "if real footage is unavailable",
        "if real complaint video is unavailable",
        "if footage is unavailable",
        "fallback:",
        "(fallback",
        "fallback plan",
        "production fallback",
        "asset fallback",
        "contingency:",
        "alternative footage",
        "alternative shot",
        "replacement shot",
    ]

    # 1. Check in asset description
    if any(ind in norm_desc for ind in fallback_indicators):
        return True

    # 2. Check in asset name
    if any(ind in norm_name for ind in fallback_indicators):
        return True

    # 3. Check in script text
    for ind in fallback_indicators:
        if ind in norm_script:
            return True

    # 4. Check if there is an explicit fallback paired in asset_items
    for a in asset_items:
        if a.asset_status == AssetStatus.NEEDS_CREATION:
            if "fallback" in a.asset_name.lower() or "alternative" in a.asset_name.lower():
                return True

    return False


def evaluate_readiness_gate(
    critic_verdict: str,
    critic_structural_issues: Sequence[str],
    concept_integrity_intact: bool,
    resolutions: Sequence[PlaceholderResolutionItem],
    provenance_items: Sequence[ProvenanceItem],
    asset_items: Sequence[AssetItem],
    unresolved_issues: Sequence[str],
    script_text: str = "",
    brief: Optional[ContentBrief] = None,
) -> Tuple[ScriptStatus, PublicationStatus, List[str], ReadinessMatrix]:
    """
    Deterministically evaluates the 8 strict conditions for ScriptStatus.READY_TO_SHOOT:

    1. Final structural Critic verdict is PASS or PASS WITH OPTIONAL OPPORTUNITIES.
    2. No unresolved factual assertion in spoken/on-screen copy remains CREATIVE_PLACEHOLDER or unsupported REAL claim.
    3. All VERIFY_BEFORE_PUBLISHING claims appearing as factual script assertions have been verified, removed, rewritten, or reframed.
    4. Reenactments/hypotheticals are clearly framed so they are not presented as historical fact.
    5. Selected concept integrity remains intact.
    6. No unresolved provenance conflict materially affects script truth.
    7. Critic has not left a blocking structural failure.
    8. No materially required ASSET_UNKNOWN remains without an explicit viable production fallback.

    PublicationStatus remains strictly PublicationStatus.NOT_READY throughout Phase 6B.
    """
    blocking_reasons: List[str] = []

    # 1. Critic structural verdict check
    norm_verdict = critic_verdict.strip().upper()
    valid_pass = ("PASS" in norm_verdict and "FAIL" not in norm_verdict and "REVISE" not in norm_verdict)
    if not valid_pass:
        blocking_reasons.append(f"CRITIC_VERDICT_BLOCKING: Final Critic structural verdict was '{critic_verdict}'.")

    # 2. Concept integrity check
    if not concept_integrity_intact:
        blocking_reasons.append("CONCEPT_INTEGRITY_DRIFT: Script diverged from locked selected concept foundation.")

    # 3. Unresolved placeholder / fact assertions in copy check
    for r in resolutions:
        if not r.is_resolved:
            # Check if this item is actually in script copy
            if check_text_contains_claim(script_text, r.item):
                blocking_reasons.append(
                    f"UNRESOLVED_FACTUAL_ASSERTION: Claim '{r.item}' ({r.resolution_action.value}) remains unverified in script copy."
                )

    # 4. Provenance items check
    for p in provenance_items:
        if p.fact_status == FactStatus.VERIFY_BEFORE_PUBLISHING:
            # If appears in script text without reframing or resolution
            if check_text_contains_claim(script_text, p.claim):
                if not is_claim_reframed_or_disclaimed(script_text, p.claim):
                    msg = f"UNVERIFIED_CLAIM_IN_COPY: '{p.claim}' asserted as fact in script copy."
                    if msg not in blocking_reasons:
                        blocking_reasons.append(msg)
        elif p.fact_status == FactStatus.CREATIVE_PLACEHOLDER:
            if check_text_contains_claim(script_text, p.claim):
                msg = f"CREATIVE_PLACEHOLDER_IN_COPY: Placeholder '{p.claim}' asserted in script copy."
                if msg not in blocking_reasons:
                    blocking_reasons.append(msg)

    # 5. Provenance conflicts check
    for issue in unresolved_issues:
        if "PROVENANCE_CONFLICT" in issue:
            # Extract claim
            m = re.search(r"'(.*?)'", issue)
            if m:
                conflict_claim = m.group(1)
                if check_text_contains_claim(script_text, conflict_claim):
                    if not is_claim_reframed_or_disclaimed(script_text, conflict_claim):
                        msg = f"UNRESOLVED_PROVENANCE_CONFLICT: {issue}"
                        if msg not in blocking_reasons:
                            blocking_reasons.append(msg)

    # 6. Critic structural issues check
    for issue in critic_structural_issues:
        if isinstance(issue, str) and issue.strip():
            issue_clean = issue.strip()
            issue_upper = issue_clean.upper()
            if any(k in issue_upper for k in ["FAIL", "BLOCK", "FATAL", "UNACCEPTABLE", "SEVERE"]):
                blocking_reasons.append(f"CRITIC_STRUCTURAL_FAILURE: {issue_clean}")

    # 7. Asset tracking & separation:
    asset_confirmed_names: List[str] = []
    asset_unknown_names: List[str] = []
    needs_creation_names: List[str] = []

    for a in asset_items:
        if a.asset_status == AssetStatus.ASSET_CONFIRMED:
            asset_confirmed_names.append(a.asset_name)
        elif a.asset_status == AssetStatus.ASSET_UNKNOWN:
            asset_unknown_names.append(a.asset_name)
        elif a.asset_status == AssetStatus.NEEDS_CREATION:
            needs_creation_names.append(a.asset_name)

    # 8. Asset executability check (Condition 8):
    # NEEDS_CREATION is explicitly permitted for READY_TO_SHOOT (production tasks).
    # ASSET_UNKNOWN: Evaluated for execution dependency.
    # If the script materially depends on an ASSET_UNKNOWN item and there is no explicit
    # viable fallback / replacement production path specified, script remains DIRECTION_SCRIPT.
    for a in asset_items:
        if a.asset_status == AssetStatus.ASSET_UNKNOWN:
            if is_asset_materially_required(a.asset_name, a.description, script_text):
                if not check_asset_has_explicit_fallback(a.asset_name, a.description, script_text, asset_items):
                    blocking_reasons.append(
                        f"ASSET_UNKNOWN_UNRESOLVED: Script materially requires unconfirmed asset '{a.asset_name}' "
                        f"without an explicit viable production fallback."
                    )

    # Assemble ReadinessMatrix
    script_status = ScriptStatus.READY_TO_SHOOT if len(blocking_reasons) == 0 else ScriptStatus.DIRECTION_SCRIPT
    publication_status = PublicationStatus.NOT_READY

    matrix = ReadinessMatrix(
        script_status=script_status,
        publication_status=publication_status,
        asset_confirmed=asset_confirmed_names,
        asset_unknown=asset_unknown_names,
        needs_creation=needs_creation_names,
        unresolved_factual_claims=[r.item for r in resolutions if not r.is_resolved],
    )

    return script_status, publication_status, blocking_reasons, matrix
