"""
Deterministic output formatters for Short-Form Content Orchestrator V1 (Loop A).

Transforms internal orchestrator and agent states into human-readable,
auditable Decision Packages.

Guarantees:
- Deterministic presentation.
- Displays all three candidate concepts in original order.
- Separates Creator Recommendation from Critic Evaluation (never merges into "System Recommendation").
- Never invents strengths, tradeoffs, or virality predictions.
- Preserves explicit wording from Creator and Critic.
- Strict separation of Epistemic Provenance and Physical Asset status.
- References presented as abstract mechanisms and forbidden surface elements only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from orchestrator.models import (
    IdeationMode,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    PsychologicalObjective,
    RetrievedReference,
)


def format_category_routing_package(
    scores: Dict[str, int],
    matched_signals: Dict[str, List[str]],
    reason: str,
    operating_mode: OperatingMode = OperatingMode.INTERACTIVE,
) -> str:
    """
    Formats an inspectable Category Routing Checkpoint when AUTO routing is ambiguous.

    Contract:
    - Never invents creative examples or recommendations without evidence.
    - Shows exact scores and user-supplied signals detected for A, B, and C.
    """
    signals_a = ", ".join(matched_signals.get("A", [])) or "None detected"
    signals_b = ", ".join(matched_signals.get("B", [])) or "None detected"
    signals_c = ", ".join(matched_signals.get("C", [])) or "None detected"

    lines = [
        "# CATEGORY ROUTING CHECKPOINT",
        "",
        "## STATUS: UNRESOLVED (REQUIRES HUMAN SELECTION)",
        f"- **Operating Mode:** {operating_mode.value}",
        f"- **Diagnosis:** {reason}",
        "",
        "## DETECTED USER-SUPPLIED SIGNALS & SCORES",
        f"- **Category A (Attention):** Score {scores.get('A', 0)}",
        f"  - Matched signals: {signals_a}",
        f"- **Category B (Attachment):** Score {scores.get('B', 0)}",
        f"  - Matched signals: {signals_b}",
        f"- **Category C (Trust):** Score {scores.get('C', 0)}",
        f"  - Matched signals: {signals_c}",
        "",
        "## HUMAN ACTION REQUIRED",
        "Deterministic confidence threshold was not met. Please explicitly select a category:",
        "- [A] Category A — Reach Engine (Psychological Objective: ATTENTION)",
        "- [B] Category B — Brand Story Engine (Psychological Objective: ATTACHMENT)",
        "- [C] Category C — Proof & Specificity Engine (Psychological Objective: TRUST)",
    ]
    return "\n".join(lines).strip()


def format_concept_decision_package(
    state: OrchestratorState,
    concepts: Sequence[Dict[str, Any]],
    evaluations: Sequence[Dict[str, Any]],
    creator_recommendation: Optional[str] = None,
    disagreements: Optional[Sequence[Dict[str, Any]]] = None,
    references: Optional[Sequence[RetrievedReference]] = None,
) -> str:
    """
    Formats the deterministic Concept Decision Package for human review at Loop A checkpoint.

    Rules:
    - Lists all candidates (exactly 3).
    - Creator recommendation is kept strictly separated from Critic evaluation.
    - Orchestrator NEVER declares a winning concept or system recommendation.
    - No invented strengths, weaknesses, or marketing labels.
    - Epistemic provenance and production assets are presented under distinct sections.
    """
    locked_cat = state.system_locked_state.locked_category.value if state.system_locked_state else "UNLOCKED"
    locked_obj = state.system_locked_state.locked_objective.value if state.system_locked_state else "UNLOCKED"

    rec_display = creator_recommendation if creator_recommendation else "No recommendation declared by Creator."

    direction = state.creative_direction
    mode_str = direction.ideation_mode.value if direction else "OPEN"

    lines: List[str] = [
        "# SHORT-FORM CONCEPT DECISION PACKAGE",
        "",
        "## SESSION METADATA",
        f"- **Session ID:** {state.session_id}",
        f"- **Pipeline Stage:** {state.pipeline_stage.value}",
        f"- **Ideation Mode:** {mode_str}",
    ]

    if direction and direction.ideation_mode == IdeationMode.DIRECTED:
        lines.append(f"- **Supplied Core Idea:** {direction.core_idea}")
        if direction.must_preserve:
            lines.append(f"- **Must Preserve:** {', '.join(direction.must_preserve)}")
        if direction.desired_hook:
            lines.append(f"- **Desired Hook:** {direction.desired_hook}")
        if direction.desired_ending:
            lines.append(f"- **Desired Ending:** {direction.desired_ending}")
        if direction.must_avoid:
            lines.append(f"- **Must Avoid:** {', '.join(direction.must_avoid)}")

    lines.extend([
        f"- **Locked Primary Category:** {locked_cat}",
        f"- **Locked Psychological Objective:** {locked_obj}",
        f"- **Operating Mode:** {state.operating_mode.value}",
        f"- **Concept Iteration Count:** {state.concept_loop.iteration_count}",
        "",
        "## 1. CREATOR RECOMMENDATION",
        f"{rec_display}",
        "*(Note: Creator recommendation is shown for human visibility only and does not influence automated routing or scoring).* ",
        "",
        "## 2. CRITIC INDEPENDENT EVALUATION SUMMARY",
    ])

    for idx, eval_dict in enumerate(evaluations, start=1):
        c_id = eval_dict.get("concept_id", f"concept_{idx}")
        v_disp = eval_dict.get("verdict_display", eval_dict.get("structural_verdict", "UNKNOWN"))
        lines.append(f"- **{c_id.upper()}:** {v_disp}")

    lines.append("")
    lines.append("## 3. CANDIDATE CONCEPTS")
    lines.append("")

    for idx, concept in enumerate(concepts, start=1):
        c_id = concept.get("concept_id", f"concept_{idx}")
        c_name = concept.get("concept_name", f"Concept {idx}")
        cat = concept.get("primary_category", locked_cat)
        obj = concept.get("objective", locked_obj)
        premise = concept.get("premise", "None stated")
        hook = concept.get("hook_mechanism", "None stated")
        amplifiers = concept.get("amplifiers", "None stated")
        payoff = concept.get("payoff", "None stated")
        assets = concept.get("assets", "None specified")
        prov = concept.get("provenance_notes", "None specified")

        # Corresponding Critic evaluation
        eval_item = evaluations[idx - 1] if idx - 1 < len(evaluations) else {}
        verdict = eval_item.get("verdict_display", eval_item.get("structural_verdict", "UNKNOWN"))
        fidelity = eval_item.get("core_idea_fidelity")
        problems = eval_item.get("structural_problems", "None identified.")
        options = eval_item.get("optional_opportunities", "None identified.")

        concept_lines = [
            f"### Candidate {idx}: {c_name} ({c_id})",
            f"- **Primary Category:** {cat}",
            f"- **Psychological Objective:** {obj}",
            f"- **Core Premise & Entry:** {premise}",
            f"- **Hook Mechanism:** {hook}",
            f"- **Selected Amplifiers:** {amplifiers}",
            f"- **Payoff & Resolution:** {payoff}",
            "",
            "#### Critic Evaluation",
            f"- **Verdict:** {verdict}",
        ]
        if fidelity:
            concept_lines.append(f"- **Core Idea Fidelity:** {fidelity}")
        concept_lines.extend([
            f"- **Structural Problems:** {problems}",
            f"- **Optional Opportunities:** {options}",
            "",
            "#### Epistemic Provenance (Truth Status)",
            f"{prov}",
            "",
            "#### Production Asset Inventory",
            f"{assets}",
            "",
            "---",
            "",
        ])
        lines.extend(concept_lines)

    # Reference Mechanisms used
    if references:
        lines.append("## 4. REFERENCE MECHANISMS UTILIZED (MECHANISM-ONLY)")
        for ref in references:
            lines.append(f"- **Reference ID:** {ref.reference_id}")
            lines.append(f"  - Abstract Mechanism: {ref.authoritative_abstract_mechanism}")
            lines.append(f"  - Forbidden Surface Elements: {', '.join(ref.forbidden_surface_elements)}")
        lines.append("")

    # Creator/Critic Disagreements
    if disagreements:
        lines.append("## 5. CREATOR / CRITIC DISAGREEMENTS")
        lines.append("Creator explicitly responded to Critic feedback with the following rationale:")
        for dis in disagreements:
            lines.append(f"- **Concept:** {dis.get('concept_id', 'Unknown')}")
            lines.append(f"  - Disposition: {dis.get('disposition', 'REJECT')}")
            lines.append(f"  - Rationale: {dis.get('rationale', 'No rationale provided')}")
        lines.append("")

    # Available Human Actions
    lines.extend([
        "## 6. AVAILABLE HUMAN ACTIONS",
        "At this checkpoint, the system stops. Please choose an action:",
        "- [1] Select Concept 1",
        "- [2] Select Concept 2",
        "- [3] Select Concept 3",
        "- [4] Request targeted revision",
        "- [5] Request fresh concepts",
        "- [6] Abort",
    ])

    return "\n".join(lines).strip()
