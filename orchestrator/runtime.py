"""
Runtime Controller layer for Short-Form Content Orchestrator V1.

Coordinates the end-to-end orchestration lifecycle across frozen Phases 1–6B:
Brief Intake & Normalization
→ Category Routing (with deterministic ambiguous checkpoint)
→ Reference Retrieval
→ Creator Concept Generation (3 concepts)
→ Critic Independent Concept Evaluation
→ Human Concept Selection Gate
→ Script Context Preparation
→ Creator Script Generation
→ Critic Independent Script Evaluation
→ Deterministic Placeholder Resolution & Readiness Gating
→ READY_TO_SHOOT Checkpoint
→ Explicit Human Publication Clearance Gate

Guarantees:
- Reuses frozen modules without modifying or duplicating business logic.
- Human authority strictly enforced at Category, Concept, and Publication gates.
- Concept selection display exposes all 3 concepts, recommendation separately,
  critic evaluation separately, and never displays a system winner.
- Resume from disk does not rerun completed model calls.
- Publication clearance requires explicit itemized human confirmation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from orchestrator.integrity import get_default_project_root, verify_frozen_components
from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
    CreativeDirection,
    FactStatus,
    IdeationMode,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    RequestedCategory,
    RetrievedReference,
    ScriptStatus,
    SelectedConceptState,
    UserOverrideEvent,
)
from orchestrator.pipeline import (
    CategoryRoutingResult,
    ConceptPipelineResult,
    ReferencePolicy,
    init_orchestrator_state,
    route_category,
    run_concept_loop,
)
from orchestrator.providers import (
    DualModelExecutor,
    LiveProviderNotConfiguredError,
    ModelExecutor,
    ProviderError,
    resolve_executor,
)
from orchestrator.script_pipeline import (
    ScriptPipelineResult,
    approve_script_iteration,
    run_script_loop,
    run_script_revision,
)
from orchestrator.selection import normalize_concept_id, select_concept
from orchestrator.session_store import (
    get_default_sessions_dir,
    load_session,
    save_session,
)


# Checkpoint types & runtime result

class CheckpointType(str, Enum):
    """Human checkpoints and terminal milestones in Orchestrator V1."""
    CATEGORY_SELECTION_REQUIRED = "CATEGORY_SELECTION_REQUIRED"
    CONCEPT_SELECTION_REQUIRED = "CONCEPT_SELECTION_REQUIRED"
    SCRIPT_REVIEW = "SCRIPT_REVIEW"
    READY_TO_SHOOT = "READY_TO_SHOOT"
    PUBLICATION_CONFIRMATION_REQUIRED = "PUBLICATION_CONFIRMATION_REQUIRED"
    READY_TO_PUBLISH = "READY_TO_PUBLISH"
    COMPLETED = "COMPLETED"


@dataclass
class RuntimeResult:
    """Standardized response container for all runtime operations."""
    session_id: str
    current_stage: PipelineStage
    state: OrchestratorState
    checkpoint_type: Optional[CheckpointType]
    human_action_required: bool
    display_payload: str
    unresolved_issues: List[str]
    script_status: Optional[ScriptStatus]
    publication_status: PublicationStatus
    blocking_reasons: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# Deterministic display formatters

def format_concept_selection_display(state: OrchestratorState) -> str:
    """
    Renders human-facing display for the Concept Selection checkpoint.
    Exposes all 3 concepts, psychological job, premise, key mechanism,
    Critic verdict, important warning, and Creator recommendation separately.
    NEVER displays a system winner.
    """
    direction = state.creative_direction
    is_directed = bool(direction and direction.ideation_mode == IdeationMode.DIRECTED)
    mode_str = direction.ideation_mode.value if direction else "OPEN"
    creator_role = "Develop executions of supplied idea" if is_directed else "Invent concepts"
    candidate_label = "Execution" if is_directed else "Concept"

    cat_val = state.system_locked_state.locked_category.value if state.system_locked_state else state.content_brief.locked_category.value
    obj_val = state.system_locked_state.locked_objective.value if state.system_locked_state else state.content_brief.locked_objective.value

    lines = [
        "================================================================================",
        "                     CONCEPT SELECTION CHECKPOINT",
        "================================================================================",
        f"Session ID:    {state.session_id}",
        f"Stage:         {state.pipeline_stage.value}",
        f"Ideation Mode: {mode_str}",
        f"Creator Role:  {creator_role}",
    ]

    if is_directed and direction:
        lines.append(f"Core Idea:     {direction.core_idea}")
        preserve_str = ", ".join(direction.must_preserve) if direction.must_preserve else "None"
        lines.append(f"Must Preserve: {preserve_str}")

    lines.extend([
        f"Category:      {cat_val} ({obj_val})",
        f"Objective:     {obj_val}",
        "",
        "Please evaluate the candidate concepts below and choose one direction.",
        "--------------------------------------------------------------------------------",
    ])

    concepts = state.concept_loop.creator_concepts
    evaluations = {e.get("concept_id", "").lower(): e for e in state.concept_loop.critic_evaluations}

    for idx, c in enumerate(concepts, 1):
        c_id = c.get("concept_id", f"concept_{idx}").lower()
        ev = evaluations.get(c_id, {})

        lines.extend([
            f"## {candidate_label} {idx}: {c.get('concept_name', 'Untitled')}",
            f"Concept ID:        {c.get('concept_id', f'concept_{idx}')}",
            f"Psychological Job: {c.get('objective', state.content_brief.locked_objective.value)}",
            f"Premise:           {c.get('premise', 'N/A')}",
            f"Key Mechanism:     {c.get('hook_mechanism', 'N/A')}",
            f"Critic Verdict:    {ev.get('structural_verdict', 'PENDING')}",
        ])
        if is_directed:
            fidelity = ev.get("core_idea_fidelity", "UNKNOWN")
            lines.append(f"Core Idea Fidelity: {fidelity}")
        lines.extend([
            f"Important Warning: {ev.get('primary_risk', 'None identified')}",
            "",
        ])

    lines.extend([
        "--------------------------------------------------------------------------------",
        "## CREATOR RECOMMENDATION (Reference only — NOT a system decision)",
        f"{state.concept_loop.creator_recommendation or 'No recommendation provided.'}",
        "",
        "Note: The Orchestrator selects no winner. Final creative selection rests with Human.",
        "================================================================================",
    ])

    return "\n".join(lines)


def format_ready_to_shoot_display(state: OrchestratorState, blocking_reasons: Optional[List[str]] = None) -> str:
    """
    Renders user-facing display at READY_TO_SHOOT or SCRIPT_REVIEW milestone.
    Includes Selected Concept, Final Script, Shot / Production Plan,
    Fact & Provenance Notes, Assets, Critic Notes, Optional Opportunities,
    Script Readiness, and Publication Status.
    """
    sc = state.selected_concept_state
    script = state.script_loop.creator_script or {}
    critic = state.script_loop.critic_script_evaluation or {}
    rm = state.readiness_matrix

    direction = state.creative_direction
    mode_str = direction.ideation_mode.value if direction else "OPEN"

    lines = [
        "================================================================================",
        "                     SCRIPT READINESS & PRODUCTION PACKAGE",
        "================================================================================",
        f"Session ID:         {state.session_id}",
        f"Stage:              {state.pipeline_stage.value}",
        f"Ideation Mode:      {mode_str}",
    ]
    if direction and direction.ideation_mode == IdeationMode.DIRECTED:
        lines.append(f"Core Idea:          {direction.core_idea}")
    lines.extend([
        f"Script Readiness:   {rm.script_status.value}",
        f"Publication Status: {rm.publication_status.value}",
        "",
    ])

    if blocking_reasons:
        lines.extend([
            "### BLOCKING REASONS FOR SHOOT READINESS:",
            *[f" - [!] {r}" for r in blocking_reasons],
            "",
        ])

    lines.extend([
        "--------------------------------------------------------------------------------",
        "## 1. Selected Concept Foundation",
        f"Concept ID:   {sc.concept_id if sc else 'N/A'}",
        f"Concept Name: {sc.concept_name if sc else 'N/A'}",
        f"Category:     {sc.primary_category.value if sc else 'N/A'}",
        f"Objective:    {sc.objective.value if sc else 'N/A'}",
        f"Premise:      {sc.premise if sc else 'N/A'}",
        "",
        "--------------------------------------------------------------------------------",
        "## 2. Final Script",
        script.get("script_text") or script.get("spoken_dialogue") or script.get("raw_text", "N/A"),
        "",
        "--------------------------------------------------------------------------------",
        "## 3. Shot / Production Plan",
        script.get("visual_actions", "N/A"),
        "",
        "--------------------------------------------------------------------------------",
        "## 4. Fact & Provenance Notes",
    ])

    prov_items = script.get("provenance_items") or (sc.provenance if sc else [])
    for p in prov_items:
        if isinstance(p, dict):
            claim = p.get("claim", "")
            st = p.get("fact_status", "")
        else:
            claim = p.claim
            st = p.fact_status.value
        lines.append(f" - [{st}] {claim}")

    lines.extend([
        "",
        "--------------------------------------------------------------------------------",
        "## 5. Assets",
    ])

    asset_items = script.get("asset_items") or (sc.assets if sc else [])
    for a in asset_items:
        if isinstance(a, dict):
            name = a.get("asset_name", "")
            st = a.get("asset_status", "")
        else:
            name = a.asset_name
            st = a.asset_status.value
        lines.append(f" - [{st}] {name}")

    lines.extend([
        "",
        "--------------------------------------------------------------------------------",
        "## 6. Critic Notes",
        f"Verdict: {critic.get('structural_verdict', 'N/A')}",
        f"Feedback: {critic.get('overall_critique') or critic.get('raw_text', 'N/A')}",
        "",
        "--------------------------------------------------------------------------------",
        "## 7. Remaining Optional Opportunities",
    ])

    opps = critic.get("optional_amplifiers") or critic.get("opportunities") or []
    if isinstance(opps, list) and opps:
        for op in opps:
            lines.append(f" - {op}")
    else:
        lines.append(" - None")

    lines.extend([
        "",
        "================================================================================",
        f"Script Readiness: {rm.script_status.value}",
        f"Publication:      {rm.publication_status.value} (Requires explicit human clearance)",
        "================================================================================",
    ])

    return "\n".join(lines)


def format_category_selection_display(routing_res: CategoryRoutingResult) -> str:
    """Renders human checkpoint for ambiguous category routing."""
    lines = [
        "================================================================================",
        "                    CATEGORY SELECTION REQUIRED",
        "================================================================================",
        "Automated category routing detected ambiguous signals across categories:",
        f"Reason: {routing_res.reason}",
        "",
        "Scores & Signals Detected:",
    ]
    for cat in ("A", "B", "C"):
        name = {"A": "A (Attention)", "B": "B (Attachment)", "C": "C (Trust)"}[cat]
        signals = routing_res.matched_signals.get(cat, [])
        score = routing_res.scores.get(cat, 0)
        lines.append(f" - Category {name}: Score {score} | Signals: {', '.join(signals) if signals else 'None'}")

    lines.extend([
        "",
        "Human Action Required: Please choose category A, B, or C to lock creative foundation.",
        "================================================================================",
    ])
    return "\n".join(lines)


# Runtime API entry points

def start_session(
    brief_input: Union[Dict[str, Any], ContentBrief, str, Path],
    executor: Optional[ModelExecutor] = None,
    creator_executor: Optional[ModelExecutor] = None,
    critic_executor: Optional[ModelExecutor] = None,
    operating_mode: OperatingMode = OperatingMode.INTERACTIVE,
    reference_policy: ReferencePolicy = ReferencePolicy.AUTO,
    explicit_reference_query: Optional[str] = None,
    session_id: Optional[str] = None,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
    creative_direction: Optional[CreativeDirection] = None,
) -> RuntimeResult:
    """
    Starts a new content session from raw brief input.
    Executes Loop A through Category Routing and Concept Generation.
    Halts at CATEGORY_SELECTION_REQUIRED if routing is ambiguous,
    or at AWAITING_CONCEPT_SELECTION with exactly 3 concepts.
    """
    verify_frozen_components(project_root=project_root)

    # Resolve model executor
    active_executor: ModelExecutor
    if creator_executor is not None and critic_executor is not None:
        active_executor = DualModelExecutor(creator_executor=creator_executor, critic_executor=critic_executor)
    elif executor is not None:
        active_executor = executor
    else:
        active_executor = resolve_executor()

    concept_res: ConceptPipelineResult = run_concept_loop(
        raw_brief=brief_input,
        executor=active_executor,
        operating_mode=operating_mode,
        reference_policy=reference_policy,
        explicit_reference_query=explicit_reference_query,
        session_id=session_id,
        project_root=project_root,
        creative_direction=creative_direction,
    )

    state = concept_res.state
    save_session(state, directory=sessions_dir)

    if concept_res.checkpoint == "CATEGORY_ROUTING_DECISION":
        return RuntimeResult(
            session_id=state.session_id,
            current_stage=state.pipeline_stage,
            state=state,
            checkpoint_type=CheckpointType.CATEGORY_SELECTION_REQUIRED,
            human_action_required=True,
            display_payload=format_category_selection_display(concept_res.routing_result),
            unresolved_issues=state.unresolved_issues,
            script_status=None,
            publication_status=PublicationStatus.NOT_READY,
            metadata={"routing_scores": concept_res.routing_result.scores if concept_res.routing_result else {}},
        )

    return RuntimeResult(
        session_id=state.session_id,
        current_stage=state.pipeline_stage,
        state=state,
        checkpoint_type=CheckpointType.CONCEPT_SELECTION_REQUIRED,
        human_action_required=True,
        display_payload=format_concept_selection_display(state),
        unresolved_issues=state.unresolved_issues,
        script_status=None,
        publication_status=PublicationStatus.NOT_READY,
        metadata={
            "creator_call_count": concept_res.creator_call_count,
            "critic_call_count": concept_res.critic_call_count,
            "concept_count": len(state.concept_loop.creator_concepts),
        },
    )


def resume_session(
    session_id: str,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Resumes an existing session from disk without re-executing any completed model calls.
    Returns current stage and formatted checkpoint display.
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    checkpoint: Optional[CheckpointType] = None
    human_action_required = False
    display_payload = ""

    if state.pipeline_stage == PipelineStage.CATEGORY_ROUTING:
        checkpoint = CheckpointType.CATEGORY_SELECTION_REQUIRED
        human_action_required = True
        routing_res = route_category(state.content_brief, mode=state.operating_mode)
        display_payload = format_category_selection_display(routing_res)

    elif state.pipeline_stage == PipelineStage.AWAITING_CONCEPT_SELECTION:
        checkpoint = CheckpointType.CONCEPT_SELECTION_REQUIRED
        human_action_required = True
        display_payload = format_concept_selection_display(state)

    elif state.pipeline_stage == PipelineStage.SCRIPT_CONTEXT_CHECK:
        checkpoint = CheckpointType.CONCEPT_SELECTION_REQUIRED
        human_action_required = True
        direction = state.creative_direction
        mode_str = direction.ideation_mode.value if direction else "OPEN"
        lines = [
            f"Session ID:    {state.session_id}",
            f"Stage:         {state.pipeline_stage.value}",
            f"Ideation Mode: {mode_str}",
        ]
        if direction and direction.ideation_mode == IdeationMode.DIRECTED:
            lines.append(f"Core Idea:     {direction.core_idea}")
        cat_val = state.system_locked_state.locked_category.value if state.system_locked_state else state.content_brief.locked_category.value
        obj_val = state.system_locked_state.locked_objective.value if state.system_locked_state else state.content_brief.locked_objective.value
        lines.extend([
            f"Category:      {cat_val} ({obj_val})",
            f"Selected Concept: {state.selected_concept_state.concept_name if state.selected_concept_state else 'N/A'}",
            "Invoke continue_script_loop() to proceed with script generation.",
        ])
        display_payload = "\n".join(lines)

    elif state.pipeline_stage == PipelineStage.SCRIPT_REVIEW:
        checkpoint = CheckpointType.SCRIPT_REVIEW
        human_action_required = True
        latest = state.script_loop.iterations[-1] if state.script_loop.iterations else None
        display_payload = "\n".join([
            f"Session ID:    {state.session_id}",
            "Stage:         SCRIPT_REVIEW",
            f"Current Version: {latest.version if latest else 'N/A'}",
            "Human Action: Approve the current script or request a revision.",
        ])

    elif state.pipeline_stage == PipelineStage.READY_TO_SHOOT:
        checkpoint = CheckpointType.READY_TO_SHOOT
        human_action_required = (state.readiness_matrix.publication_status != PublicationStatus.READY_TO_PUBLISH)
        display_payload = format_ready_to_shoot_display(state)

    elif state.pipeline_stage == PipelineStage.PLACEHOLDER_RESOLUTION:
        checkpoint = CheckpointType.SCRIPT_REVIEW
        human_action_required = True
        display_payload = format_ready_to_shoot_display(state, blocking_reasons=state.unresolved_issues)

    else:
        checkpoint = None
        human_action_required = False
        direction = state.creative_direction
        mode_str = direction.ideation_mode.value if direction else "OPEN"
        lines = [
            f"Session ID:    {state.session_id}",
            f"Stage:         {state.pipeline_stage.value}",
            f"Ideation Mode: {mode_str}",
        ]
        if direction and direction.ideation_mode == IdeationMode.DIRECTED:
            lines.append(f"Core Idea:     {direction.core_idea}")
        cat_val = state.system_locked_state.locked_category.value if state.system_locked_state else state.content_brief.locked_category.value
        obj_val = state.system_locked_state.locked_objective.value if state.system_locked_state else state.content_brief.locked_objective.value
        lines.append(f"Category:      {cat_val} ({obj_val})")
        display_payload = "\n".join(lines)

    return RuntimeResult(
        session_id=state.session_id,
        current_stage=state.pipeline_stage,
        state=state,
        checkpoint_type=checkpoint,
        human_action_required=human_action_required,
        display_payload=display_payload,
        unresolved_issues=state.unresolved_issues,
        script_status=state.readiness_matrix.script_status,
        publication_status=state.readiness_matrix.publication_status,
    )


def submit_category_selection(
    session_id: str,
    category: Union[str, LockedCategory],
    executor: Optional[ModelExecutor] = None,
    creator_executor: Optional[ModelExecutor] = None,
    critic_executor: Optional[ModelExecutor] = None,
    reference_policy: ReferencePolicy = ReferencePolicy.AUTO,
    explicit_reference_query: Optional[str] = None,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Submits human category selection when AUTO routing was ambiguous.
    Locks selected category & objective, advances to Creator concept generation,
    and stops at AWAITING_CONCEPT_SELECTION.
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    cat_str = category.value if isinstance(category, LockedCategory) else str(category).strip().upper()
    if cat_str not in ("A", "B", "C"):
        raise ValueError(f"Invalid category '{category}'. Must be 'A', 'B', or 'C'.")

    locked_cat = LockedCategory(cat_str)
    objective_map = {
        LockedCategory.A: PsychologicalObjective.ATTENTION,
        LockedCategory.B: PsychologicalObjective.ATTACHMENT,
        LockedCategory.C: PsychologicalObjective.TRUST,
    }
    locked_obj = objective_map[locked_cat]

    brief = state.content_brief
    brief.requested_category = RequestedCategory(cat_str)
    brief.locked_category = locked_cat
    brief.locked_objective = locked_obj

    active_executor: ModelExecutor
    if creator_executor is not None and critic_executor is not None:
        active_executor = DualModelExecutor(creator_executor=creator_executor, critic_executor=critic_executor)
    elif executor is not None:
        active_executor = executor
    else:
        active_executor = resolve_executor()

    # Continue concept loop from intake
    concept_res = run_concept_loop(
        raw_brief=brief,
        executor=active_executor,
        operating_mode=state.operating_mode,
        reference_policy=reference_policy,
        explicit_reference_query=explicit_reference_query,
        session_id=state.session_id,
        project_root=project_root,
        creative_direction=state.creative_direction,
    )

    new_state = concept_res.state
    save_session(new_state, directory=sessions_dir)

    return RuntimeResult(
        session_id=new_state.session_id,
        current_stage=new_state.pipeline_stage,
        state=new_state,
        checkpoint_type=CheckpointType.CONCEPT_SELECTION_REQUIRED,
        human_action_required=True,
        display_payload=format_concept_selection_display(new_state),
        unresolved_issues=new_state.unresolved_issues,
        script_status=None,
        publication_status=PublicationStatus.NOT_READY,
        metadata={
            "creator_call_count": concept_res.creator_call_count,
            "critic_call_count": concept_res.critic_call_count,
            "concept_count": len(new_state.concept_loop.creator_concepts),
        },
    )


def submit_concept_selection(
    session_id: str,
    selected_concept_id: Any,
    user_notes: Optional[str] = None,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Submits human concept choice at the AWAITING_CONCEPT_SELECTION gate.
    Locks SelectedConceptState verbatim, creates Production Context, and halts
    at SCRIPT_CONTEXT_CHECK.
    Does NOT silently execute Script Mode (preserves the checkpoint).
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    updated_state, prod_context = select_concept(
        state=state,
        concept_id=selected_concept_id,
        user_notes=user_notes,
    )

    save_session(updated_state, directory=sessions_dir)

    display = (
        f"Concept '{updated_state.selected_concept_state.concept_id}' successfully locked.\n"
        f"Name:               {updated_state.selected_concept_state.concept_name}\n"
        f"Stage:              SCRIPT_CONTEXT_CHECK\n"
        f"Assets Confirmed:   {len(updated_state.readiness_matrix.asset_confirmed)}\n"
        f"Assets Unknown:     {len(updated_state.readiness_matrix.asset_unknown)}\n"
        f"Needs Creation:     {len(updated_state.readiness_matrix.needs_creation)}\n"
        f"Unresolved Claims:  {len(updated_state.readiness_matrix.unresolved_factual_claims)}\n\n"
        "Human Action: Call continue_script_loop() when ready to generate the production script."
    )

    return RuntimeResult(
        session_id=updated_state.session_id,
        current_stage=updated_state.pipeline_stage,
        state=updated_state,
        checkpoint_type=CheckpointType.CONCEPT_SELECTION_REQUIRED,
        human_action_required=True,
        display_payload=display,
        unresolved_issues=updated_state.unresolved_issues,
        script_status=updated_state.readiness_matrix.script_status,
        publication_status=PublicationStatus.NOT_READY,
    )


def continue_script_loop(
    session_id: str,
    executor: Optional[ModelExecutor] = None,
    creator_executor: Optional[ModelExecutor] = None,
    critic_executor: Optional[ModelExecutor] = None,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Generates and critiques one script from SCRIPT_CONTEXT_CHECK, then stops for human review.
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    if state.pipeline_stage != PipelineStage.SCRIPT_CONTEXT_CHECK:
        raise ValueError(
            f"Cannot continue script loop from stage '{state.pipeline_stage.value}'. "
            f"Expected SCRIPT_CONTEXT_CHECK."
        )

    active_executor: ModelExecutor
    if creator_executor is not None and critic_executor is not None:
        active_executor = DualModelExecutor(creator_executor=creator_executor, critic_executor=critic_executor)
    elif executor is not None:
        active_executor = executor
    else:
        active_executor = resolve_executor()

    script_res: ScriptPipelineResult = run_script_loop(
        state=state,
        executor=active_executor,
        references=state.retrieved_references,
        project_root=project_root,
    )

    new_state = script_res.state
    save_session(new_state, directory=sessions_dir)

    return RuntimeResult(
        session_id=new_state.session_id,
        current_stage=new_state.pipeline_stage,
        state=new_state,
        checkpoint_type=CheckpointType.SCRIPT_REVIEW,
        human_action_required=True,
        display_payload="Script and Critic evaluation are ready. Approve the script or request a revision.",
        unresolved_issues=new_state.unresolved_issues,
        script_status=new_state.readiness_matrix.script_status,
        publication_status=new_state.readiness_matrix.publication_status,
        blocking_reasons=script_res.blocking_reasons,
        metadata={
            "creator_call_count": script_res.creator_call_count,
            "critic_call_count": script_res.critic_call_count,
        },
    )


def request_script_revision(
    session_id: str,
    user_feedback: Optional[str] = None,
    executor: Optional[ModelExecutor] = None,
    creator_executor: Optional[ModelExecutor] = None,
    critic_executor: Optional[ModelExecutor] = None,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """Run one human-requested Creator/Critic revision and return to SCRIPT_REVIEW."""
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)
    if state.pipeline_stage != PipelineStage.SCRIPT_REVIEW:
        raise ValueError("Script revision is only available at SCRIPT_REVIEW.")
    if len((user_feedback or "")) > 4000:
        raise ValueError("Revision feedback cannot exceed 4000 characters.")
    if creator_executor is not None and critic_executor is not None:
        active_executor: ModelExecutor = DualModelExecutor(creator_executor=creator_executor, critic_executor=critic_executor)
    elif executor is not None:
        active_executor = executor
    else:
        active_executor = resolve_executor()
    result = run_script_revision(
        state=state, executor=active_executor, user_feedback=user_feedback,
        references=state.retrieved_references, project_root=project_root,
    )
    save_session(result.state, directory=sessions_dir)
    return RuntimeResult(
        session_id=session_id, current_stage=result.state.pipeline_stage, state=result.state,
        checkpoint_type=CheckpointType.SCRIPT_REVIEW, human_action_required=True,
        display_payload="A new script version and Critic evaluation are ready for your review.",
        unresolved_issues=result.state.unresolved_issues,
        script_status=result.state.readiness_matrix.script_status,
        publication_status=PublicationStatus.NOT_READY,
        blocking_reasons=result.blocking_reasons,
        metadata={"creator_call_count": result.creator_call_count, "critic_call_count": result.critic_call_count},
    )


def approve_script(
    session_id: str,
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """Approve the latest script and run existing deterministic truth/readiness checks."""
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)
    result = approve_script_iteration(state)
    save_session(result.state, directory=sessions_dir)
    is_ready = result.state.readiness_matrix.script_status == ScriptStatus.READY_TO_SHOOT
    return RuntimeResult(
        session_id=session_id, current_stage=result.state.pipeline_stage, state=result.state,
        checkpoint_type=CheckpointType.READY_TO_SHOOT if is_ready else CheckpointType.SCRIPT_REVIEW,
        human_action_required=not is_ready,
        display_payload=format_ready_to_shoot_display(result.state, None if is_ready else result.blocking_reasons),
        unresolved_issues=result.state.unresolved_issues,
        script_status=result.state.readiness_matrix.script_status,
        publication_status=PublicationStatus.NOT_READY,
        blocking_reasons=result.blocking_reasons,
    )


# Publication clearance

def confirm_publication_item(
    session_id: str,
    item_id: str,
    resolution: str = "verified",
    notes: str = "",
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Explicitly resolves a specific unverified claim or missing asset for publication.
    Disallows generic 'confirm all' blind approvals.
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    norm_target = item_id.strip().lower()
    if not norm_target:
        raise ValueError("item_id cannot be empty.")

    matched = False

    # 1. Check unresolved factual claims
    remaining_claims = []
    for claim in state.readiness_matrix.unresolved_factual_claims:
        if norm_target in claim.lower() or claim.lower() in norm_target:
            matched = True
        else:
            remaining_claims.append(claim)
    state.readiness_matrix.unresolved_factual_claims = remaining_claims

    # 2. Check asset_unknown
    remaining_unknown = []
    for asset in state.readiness_matrix.asset_unknown:
        if norm_target in asset.lower() or asset.lower() in norm_target:
            matched = True
            state.readiness_matrix.asset_confirmed.append(f"{asset} (Confirmed: {resolution})")
        else:
            remaining_unknown.append(asset)
    state.readiness_matrix.asset_unknown = remaining_unknown

    # 3. Check unresolved issues
    remaining_issues = []
    for issue in state.unresolved_issues:
        if norm_target in issue.lower() or issue.lower() in norm_target:
            matched = True
        else:
            remaining_issues.append(issue)
    state.unresolved_issues = remaining_issues

    # 4. Check placeholder resolutions
    for pres in state.script_loop.placeholder_resolutions:
        p_item = pres.get("item", "")
        if norm_target in p_item.lower() or p_item.lower() in norm_target:
            matched = True
            pres["is_resolved"] = True
            pres["remaining_requirement"] = f"Resolved: {resolution}. {notes}".strip()

    if not matched:
        raise ValueError(
            f"Item '{item_id}' not found among unresolved claims, unknown assets, or open issues."
        )

    # Log user resolution event
    state.state_revision += 1
    state.user_override_history.append(
        UserOverrideEvent(
            revision=state.state_revision,
            timestamp=notes or "HUMAN_ITEM_CONFIRMATION",
            field_changed=f"item_resolution:{item_id}",
            old_value="UNRESOLVED",
            new_value=resolution,
            reason="HUMAN_PUBLICATION_ITEM_CONFIRMATION",
        )
    )

    save_session(state, directory=sessions_dir)
    return resume_session(session_id, sessions_dir=sessions_dir, project_root=project_root)


def confirm_for_publication(
    session_id: str,
    human_confirmation: bool = False,
    confirmation_notes: str = "",
    sessions_dir: Optional[Union[str, Path]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> RuntimeResult:
    """
    Authoritative Human Publication Clearance Gate.
    Publication status becomes READY_TO_PUBLISH ONLY when:
    1. Script is READY_TO_SHOOT.
    2. All publication-blocking factual claims are resolved.
    3. Provenance conflicts are resolved.
    4. Required real-world asset assumptions are confirmed/replaced.
    5. Explicit human confirmation is provided (human_confirmation=True).
    """
    verify_frozen_components(project_root=project_root)
    state = load_session(session_id, directory=sessions_dir)

    blocking_reasons: List[str] = []

    # 1. Script readiness check
    if state.readiness_matrix.script_status != ScriptStatus.READY_TO_SHOOT:
        blocking_reasons.append(
            f"Script is not READY_TO_SHOOT (current: {state.readiness_matrix.script_status.value})."
        )

    # 2. Unresolved factual claims check
    if state.readiness_matrix.unresolved_factual_claims:
        blocking_reasons.append(
            f"Unresolved factual claims remain: {state.readiness_matrix.unresolved_factual_claims}"
        )

    # 3. Provenance conflicts check
    blocking_conflicts = [
        issue for issue in state.unresolved_issues
        if "CONFLICT" in issue.upper() or "UNSUPPORTED" in issue.upper()
    ]
    if blocking_conflicts:
        blocking_reasons.append(f"Unresolved provenance conflicts: {blocking_conflicts}")

    # 4. Unknown asset assumptions check
    if state.readiness_matrix.asset_unknown:
        blocking_reasons.append(
            f"Unconfirmed real-world assets remain: {state.readiness_matrix.asset_unknown}"
        )

    # 5. Explicit human confirmation check
    if not human_confirmation:
        blocking_reasons.append(
            "Explicit human confirmation flag (human_confirmation=True) was not provided."
        )

    if blocking_reasons:
        return RuntimeResult(
            session_id=state.session_id,
            current_stage=state.pipeline_stage,
            state=state,
            checkpoint_type=CheckpointType.PUBLICATION_CONFIRMATION_REQUIRED,
            human_action_required=True,
            display_payload=format_ready_to_shoot_display(state, blocking_reasons=blocking_reasons),
            unresolved_issues=state.unresolved_issues,
            script_status=state.readiness_matrix.script_status,
            publication_status=PublicationStatus.NOT_READY,
            blocking_reasons=blocking_reasons,
        )

    # All 5 clearance conditions satisfied -> Set READY_TO_PUBLISH
    state.readiness_matrix.publication_status = PublicationStatus.READY_TO_PUBLISH
    state.state_revision += 1
    state.user_override_history.append(
        UserOverrideEvent(
            revision=state.state_revision,
            timestamp=confirmation_notes or "PUBLICATION_CLEARED",
            field_changed="publication_status",
            old_value="NOT_READY",
            new_value="READY_TO_PUBLISH",
            reason="HUMAN_EXPLICIT_PUBLICATION_CLEARANCE",
        )
    )

    save_session(state, directory=sessions_dir)

    return RuntimeResult(
        session_id=state.session_id,
        current_stage=state.pipeline_stage,
        state=state,
        checkpoint_type=CheckpointType.READY_TO_PUBLISH,
        human_action_required=False,
        display_payload=format_ready_to_shoot_display(state),
        unresolved_issues=state.unresolved_issues,
        script_status=state.readiness_matrix.script_status,
        publication_status=PublicationStatus.READY_TO_PUBLISH,
        metadata={"cleared": True},
    )
