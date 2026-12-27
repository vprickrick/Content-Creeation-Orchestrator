"""
Concept Selection & Transition layer for Short-Form Content Orchestrator V1 (Phase 6A).

Implements the transition:
AWAITING_CONCEPT_SELECTION
→ HUMAN SELECTS ONE CONCEPT
→ validate selection
→ create SelectedConceptState
→ lock selected creative foundation
→ build Production Context
→ transition to SCRIPT_CONTEXT_CHECK

Guarantees:
- Human choice is strictly authoritative: Creator recommendation or Critic preference
  NEVER overrides user choice.
- Operates only at AWAITING_CONCEPT_SELECTION (or SCRIPT_CONTEXT_CHECK for overrides).
- Fails closed on invalid or unknown concept IDs.
- Creates SelectedConceptState verbatim from the selected candidate (no LLM, no rewriting).
- Preserves epistemic provenance and production asset inventories orthogonally.
- Supports explicit human override (increments state_revision, logs UserOverrideEvent,
  invalidates downstream script loop state, rebuilds SelectedConceptState).
- Never calls any model (Creator model calls = 0, Critic model calls = 0).
- Sets pipeline_stage = SCRIPT_CONTEXT_CHECK and halts.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from orchestrator.models import (
    AssetItem,
    ContentBrief,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PublicationStatus,
    ScriptLoopState,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
    UserOverrideEvent,
)
from orchestrator.production_context import (
    ProductionContext,
    build_production_context,
)


def normalize_concept_id(raw_id: Any) -> str:
    """
    Normalizes human concept selection input to canonical format: 'concept_1', 'concept_2', etc.

    Accepts:
    - 'concept_1', 'Concept 1', 'concept-1', '1', 'Candidate 1'
    Rejects:
    - Empty, None, unknown strings, or non-integer suffixes.
    """
    if raw_id is None:
        raise ValueError("Concept ID cannot be None.")
    s = str(raw_id).strip()
    if not s:
        raise ValueError("Concept ID cannot be empty.")

    # Match 'concept_1', 'Concept 1', 'Candidate 1', '1'
    m = re.match(r"(?i)^(?:concept|candidate)?[\s_-]*([1-9]\d*)$", s)
    if m:
        return f"concept_{m.group(1)}"

    # If already lowercase concept_X
    if re.match(r"^concept_[1-9]\d*$", s.lower()):
        return s.lower()

    raise ValueError(f"Invalid concept ID format: '{raw_id}'. Expected 'concept_1', 'concept_2', etc.")


def find_concept_candidate(
    state: OrchestratorState,
    normalized_id: str,
) -> Dict[str, Any]:
    """Finds the candidate concept dictionary in state.concept_loop."""
    for c in state.concept_loop.creator_concepts:
        c_id = c.get("concept_id")
        if c_id and c_id.lower() == normalized_id:
            return c
    # Also check matching by numeric index if stored differently
    raise ValueError(
        f"Selected concept '{normalized_id}' not found in candidate set. "
        f"Available concepts: {[c.get('concept_id') for c in state.concept_loop.creator_concepts]}"
    )


def find_critic_evaluation(
    state: OrchestratorState,
    normalized_id: str,
) -> Optional[Dict[str, Any]]:
    """Finds the associated Critic evaluation dictionary for the selected candidate."""
    for e in state.concept_loop.critic_evaluations:
        e_id = e.get("concept_id")
        if e_id and e_id.lower() == normalized_id:
            return e
    return None


def select_concept(
    state: OrchestratorState,
    concept_id: str,
    user_notes: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Tuple[OrchestratorState, ProductionContext]:
    """
    Executes the human concept selection transition.

    Execution Flow:
    1. Validates stage (must be AWAITING_CONCEPT_SELECTION or SCRIPT_CONTEXT_CHECK for override).
    2. Normalizes and validates concept_id against candidate set.
    3. Detects if this is a first-time selection or a human override:
       - First time: increments state_revision, updates human_selection and system_locked_state.
       - Override: increments state_revision, logs UserOverrideEvent, invalidates downstream
         script state, rebuilds foundation.
    4. Associates matching Critic evaluation (isolated to chosen concept).
    5. Builds ProductionContext (provenance and assets strictly separated).
    6. Constructs and locks SelectedConceptState verbatim from selected candidate.
    7. Updates ReadinessMatrix (script_status = DIRECTION_SCRIPT, publication_status = NOT_READY).
    8. Sets pipeline_stage = SCRIPT_CONTEXT_CHECK and halts (0 model calls).
    """
    allowed_stages = {
        PipelineStage.AWAITING_CONCEPT_SELECTION,
        PipelineStage.SCRIPT_CONTEXT_CHECK,
    }
    if state.pipeline_stage not in allowed_stages:
        raise ValueError(
            f"Cannot select concept in stage '{state.pipeline_stage.value}'. "
            f"Allowed stages: {[s.value for s in allowed_stages]}."
        )

    norm_id = normalize_concept_id(concept_id)
    candidate_concept = find_concept_candidate(state, norm_id)
    critic_eval = find_critic_evaluation(state, norm_id)

    ts = timestamp or datetime.now(timezone.utc).isoformat()
    old_id = state.human_selection.selected_concept_id

    # 3. Detect First Selection vs. User Override
    if old_id is not None and old_id != norm_id:
        # HUMAN OVERRIDE
        state.state_revision += 1
        override_event = UserOverrideEvent(
            revision=state.state_revision,
            timestamp=ts,
            field_changed="selected_concept_id",
            old_value=old_id,
            new_value=norm_id,
            reason="USER_OVERRIDE",
        )
        state.user_override_history.append(override_event)

        # Invalidate downstream script loop state
        state.script_loop = ScriptLoopState()
        state.selected_concept_state = None
    elif old_id is None:
        # First-time human selection
        state.state_revision += 1

    # Update human selection state
    state.human_selection.selected_concept_id = norm_id
    state.human_selection.selection_timestamp = ts
    state.human_selection.user_notes = user_notes

    # Lock in system_locked_state
    if state.system_locked_state is None:
        state.system_locked_state = SystemLockedState(
            brand=state.content_brief.brand,
            product=state.content_brief.product,
            business_goal=state.content_brief.business_goal,
            locked_category=state.content_brief.locked_category,
            locked_objective=state.content_brief.locked_objective,
            verified_product_facts=list(state.content_brief.product_facts),
            verified_story_facts=list(state.content_brief.known_story_facts),
            constraints=list(state.content_brief.constraints),
        )
    state.system_locked_state.selected_concept_id = norm_id

    # 5. Build ProductionContext
    prod_context = build_production_context(
        concept=candidate_concept,
        critic_evaluation=critic_eval,
        brief=state.content_brief,
        references=state.retrieved_references,
        system_locked_state=state.system_locked_state,
    )

    # 6. Construct SelectedConceptState verbatim (No LLM generation or rewriting)
    progression: List[str] = []
    if "progression" in candidate_concept and isinstance(candidate_concept["progression"], list):
        progression = list(candidate_concept["progression"])
    elif "progression" in candidate_concept and isinstance(candidate_concept["progression"], str):
        progression = [p.strip() for p in candidate_concept["progression"].split(";") if p.strip()]

    amplifiers: List[str] = []
    if "amplifiers" in candidate_concept and isinstance(candidate_concept["amplifiers"], list):
        amplifiers = list(candidate_concept["amplifiers"])
    elif "amplifiers" in candidate_concept and isinstance(candidate_concept["amplifiers"], str):
        amplifiers = [a.strip() for a in candidate_concept["amplifiers"].split(",") if a.strip()]

    placeholders = [p.claim for p in prod_context.creative_placeholders]
    ref_ids = [r.reference_id for r in state.retrieved_references]

    selected_state = SelectedConceptState(
        concept_id=norm_id,
        concept_name=candidate_concept.get("concept_name", "Untitled Concept"),
        primary_category=state.system_locked_state.locked_category,
        objective=state.system_locked_state.locked_objective,
        premise=candidate_concept.get("premise", ""),
        hook_mechanism=candidate_concept.get("hook_mechanism", ""),
        progression=progression,
        selected_amplifiers=amplifiers,
        payoff=candidate_concept.get("payoff", ""),
        brand_product_integration=candidate_concept.get("brand_product_integration", ""),
        reference_mechanisms=ref_ids,
        provenance=prod_context.all_provenance_items,
        assets=prod_context.all_asset_items,
        placeholders=placeholders,
    )
    state.selected_concept_state = selected_state

    # 7. Update ReadinessMatrix
    state.readiness_matrix.script_status = ScriptStatus.DIRECTION_SCRIPT
    state.readiness_matrix.publication_status = PublicationStatus.NOT_READY
    state.readiness_matrix.asset_confirmed = [a.asset_name for a in prod_context.asset_confirmed]
    state.readiness_matrix.asset_unknown = [a.asset_name for a in prod_context.asset_unknown]
    state.readiness_matrix.needs_creation = [a.asset_name for a in prod_context.needs_creation]
    state.readiness_matrix.unresolved_factual_claims = [p.claim for p in prod_context.verify_before_publishing]
    state.unresolved_issues = list(prod_context.unresolved_issues)

    # 8. Transition Stage
    state.pipeline_stage = PipelineStage.SCRIPT_CONTEXT_CHECK

    return state, prod_context
