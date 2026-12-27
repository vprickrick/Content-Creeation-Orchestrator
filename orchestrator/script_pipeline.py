"""
Script Pipeline & Loop B Controller for Short-Form Content Orchestrator V1 (Phase 6B).

Implements the complete Script Development Loop:
SCRIPT_CONTEXT_CHECK
→ Creator Script Generation
→ deterministic Selected Concept Integrity check
→ independent Critic Script Evaluation
→ maximum ONE Creator script revision if structurally required
→ maximum ONE Critic verification
→ deterministic Placeholder Resolution / Readiness Gate
→ final Script Package
→ stops at either DIRECTION_SCRIPT or READY_TO_SHOOT.

Invariants:
- Selected concept is the locked creative foundation (no silent concept drift).
- Orchestrator is NOT a creative script critic (no subjective scoring).
- Epistemic truth and physical asset statuses are strictly orthogonal.
- PublicationStatus.NOT_READY remains unchanged throughout Phase 6B.
- Never reenters Concept Loop (Loop A) automatically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from orchestrator.agent_harness import (
    AgentExecutionResult,
    ModelExecutor,
    format_reference_mechanisms,
    load_agent_spec,
    redact_creator_recommendation,
    run_creator_script_generation,
    run_critic_script_evaluation,
    run_critic_script_verdict_repair,
)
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
    ReadinessMatrix,
    RetrievedReference,
    ScriptIteration,
    ScriptLoopState,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
)
from orchestrator.placeholder_resolution import (
    PlaceholderResolutionItem,
    ResolutionAction,
    evaluate_readiness_gate,
    resolve_placeholders,
)
from orchestrator.production_context import (
    is_supported_by_authority,
    is_supported_by_available_assets,
    normalize_text_for_comparison,
    parse_asset_inventory,
    parse_provenance_notes,
)
from orchestrator.script_formatters import format_final_script_package


class ScriptContextInvalidError(ValueError):
    """Raised when script loop is entered with invalid context or stage."""
    pass


class SelectedConceptDriftError(ValueError):
    """Raised when Creator script deviates from locked selected concept foundation."""
    pass


class CriticScriptOutputInvalidError(ValueError):
    """Raised when Critic script output cannot be deterministically parsed."""
    def __init__(
        self,
        message: str,
        raw_output: Optional[str] = None,
        debug_artifact_path: Optional[str] = None,
    ):
        super().__init__(message)
        self.raw_output = raw_output
        self.debug_artifact_path = debug_artifact_path


@dataclass
class ScriptPipelineResult:
    """Stores the complete audit trail and output of a Script Loop run."""
    state: OrchestratorState
    script_package: str
    final_script: Dict[str, Any]
    critic_evaluation: Dict[str, Any]
    resolutions: List[PlaceholderResolutionItem]
    blocking_reasons: List[str]
    creator_call_count: int = 0
    critic_call_count: int = 0
    creator_first_pass: Optional[AgentExecutionResult] = None
    critic_first_pass: Optional[AgentExecutionResult] = None
    creator_revision: Optional[AgentExecutionResult] = None
    critic_verification: Optional[AgentExecutionResult] = None
    requires_human_input: bool = True


# Script loop entry validation

def validate_script_loop_entry(state: OrchestratorState) -> None:
    """
    Validates that orchestrator state is strictly eligible to enter Script Loop B.

    Entry conditions:
    1. pipeline_stage == PipelineStage.SCRIPT_CONTEXT_CHECK
    2. selected_concept_state is not None
    3. system_locked_state is not None
    4. system_locked_state.selected_concept_id == selected_concept_state.concept_id
    """
    if state.pipeline_stage != PipelineStage.SCRIPT_CONTEXT_CHECK:
        raise ScriptContextInvalidError(
            f"SCRIPT_CONTEXT_INVALID: Cannot begin script loop in stage '{state.pipeline_stage.value}'. "
            f"Must be at '{PipelineStage.SCRIPT_CONTEXT_CHECK.value}'."
        )

    if state.selected_concept_state is None:
        raise ScriptContextInvalidError(
            "SCRIPT_CONTEXT_INVALID: selected_concept_state is None."
        )

    if state.system_locked_state is None:
        raise ScriptContextInvalidError(
            "SCRIPT_CONTEXT_INVALID: system_locked_state is None."
        )

    if state.system_locked_state.selected_concept_id != state.selected_concept_state.concept_id:
        raise ScriptContextInvalidError(
            f"SCRIPT_CONTEXT_INVALID: system_locked_state.selected_concept_id "
            f"('{state.system_locked_state.selected_concept_id}') does not match "
            f"selected_concept_state.concept_id ('{state.selected_concept_state.concept_id}')."
        )


# Creator script parsing & provenance/asset revalidation

def parse_creator_script(
    raw_output: str,
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
) -> Dict[str, Any]:
    """
    Deterministically parses Creator Script output into structured components
    and revalidates all provenance and asset claims through Phase 6A authority rules.
    """
    if not raw_output or not raw_output.strip():
        raise ValueError("Creator script output was empty.")

    # 1. Extract metadata declarations if present
    concept_id_m = re.search(r"(?mi)^(?:-\s*)?(?:Concept\s*ID|Selected\s*Concept\s*ID)\s*[:\-–—]\s*([a-zA-Z0-9_\-]+)", raw_output)
    cat_m = re.search(r"(?mi)^(?:-\s*)?(?:Primary\s*Category|Category)\s*[:\-–—]\s*(Category\s+[ABC]|[ABC])\b", raw_output)
    obj_m = re.search(r"(?mi)^(?:-\s*)?(?:Psychological\s*Objective|Objective)\s*[:\-–—]\s*([a-zA-Z\s]+)", raw_output)
    premise_m = re.search(r"(?mi)^(?:-\s*)?(?:Core\s*Premise|Premise)\s*[:\-–—]\s*([^\n]+)", raw_output)
    hook_mech_m = re.search(r"(?mi)^(?:-\s*)?(?:Hook\s*Mechanism|Central\s*Hook)\s*[:\-–—]\s*([^\n]+)", raw_output)
    payoff_m = re.search(r"(?mi)^(?:-\s*)?(?:Payoff|Core\s*Payoff)\s*[:\-–—]\s*([^\n]+)", raw_output)

    # 2. Extract script sections
    hook_sec = re.search(r"(?mi)^#+\s*(?:1\.\s*)?Hook.*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    spoken_sec = re.search(r"(?mi)^#+\s*(?:Spoken\s+Dialogue|Spoken\s+Dialogue\s*/\s*VO|Voiceover|Dialogue).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    super_sec = re.search(r"(?mi)^#+\s*(?:On-Screen\s+Text|On-Screen\s+Text\s*\(Super\)|Super\s+Text|Text\s+Overlays).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    visual_sec = re.search(r"(?mi)^#+\s*(?:Visual\s+Actions|Visual\s+Actions\s*&?\s*Shot\s+Direction|Shot\s+Direction|Visuals).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    editing_sec = re.search(r"(?mi)^#+\s*(?:Editing\s+Notes|Editing\s+Cues|Pacing\s+Notes).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    payoff_sec = re.search(r"(?mi)^#+\s*(?:Payoff|Ending\s*/\s*Payoff).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    cta_sec = re.search(r"(?mi)^#+\s*(?:Call\s+to\s+Action|CTA).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    prov_sec = re.search(r"(?mi)^#+\s*(?:Provenance\s*Notes|Provenance\s*&\s*Fact\s*Status|Fact\s*Status).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)
    assets_sec = re.search(r"(?mi)^#+\s*(?:Assets|Asset\s*Status|Required\s*Assets|Production\s*Assets).*?\n(.*?)(?=\n#+|\Z)", raw_output, re.DOTALL)

    # Extract beat progression lines if formatted with numbers
    beats: List[str] = []
    beat_pattern = re.compile(r"(?mi)^(?:\d+\.|\-\s*Beat\s*\d+:?)\s*([^\n]+)")
    for m in beat_pattern.finditer(raw_output):
        beats.append(m.group(1).strip())

    hook_text = hook_sec.group(1).strip() if hook_sec else ""
    spoken_text = spoken_sec.group(1).strip() if spoken_sec else ""
    super_text = super_sec.group(1).strip() if super_sec else ""
    visual_text = visual_sec.group(1).strip() if visual_sec else ""
    editing_text = editing_sec.group(1).strip() if editing_sec else ""
    payoff_text = payoff_sec.group(1).strip() if payoff_sec else (payoff_m.group(1).strip() if payoff_m else "")
    cta_text = cta_sec.group(1).strip() if cta_sec else ""
    prov_text = prov_sec.group(1).strip() if prov_sec else ""
    assets_text = assets_sec.group(1).strip() if assets_sec else ""

    # Revalidate Provenance and Assets via Phase 6A Authority Layer
    parsed_prov = parse_provenance_notes(prov_text, brief=brief)
    parsed_assets = parse_asset_inventory(assets_text, brief=brief)

    # Combined provenance items
    provenance_items: List[ProvenanceItem] = (
        parsed_prov.get("REAL_SUPPLIED", [])
        + parsed_prov.get("CREATIVE_PLACEHOLDER", [])
        + parsed_prov.get("REENACTMENT_HYPOTHETICAL", [])
        + parsed_prov.get("VERIFY_BEFORE_PUBLISHING", [])
    )

    # Combined asset items
    asset_items: List[AssetItem] = (
        parsed_assets.get("ASSET_CONFIRMED", [])
        + parsed_assets.get("ASSET_UNKNOWN", [])
        + parsed_assets.get("NEEDS_CREATION", [])
    )

    # Collect unresolved conflicts
    unresolved_conflicts: List[str] = []
    unresolved_conflicts.extend(parsed_prov.get("PROVENANCE_CONFLICTS", []))
    unresolved_conflicts.extend(parsed_assets.get("ASSET_CONFLICTS", []))

    return {
        "concept_id": concept_id_m.group(1).strip() if concept_id_m else selected_concept.concept_id,
        "primary_category": cat_m.group(1).strip() if cat_m else selected_concept.primary_category.value,
        "objective": obj_m.group(1).strip() if obj_m else selected_concept.objective.value,
        "premise": premise_m.group(1).strip() if premise_m else selected_concept.premise,
        "hook_mechanism": hook_mech_m.group(1).strip() if hook_mech_m else selected_concept.hook_mechanism,
        "payoff": payoff_text,
        "hook": hook_text,
        "spoken_dialogue": spoken_text,
        "on_screen_text": super_text,
        "visual_actions": visual_text,
        "editing_notes": editing_text,
        "cta": cta_text,
        "progression": beats,
        "provenance_notes": prov_text,
        "assets_text": assets_text,
        "provenance_items": provenance_items,
        "asset_items": asset_items,
        "unresolved_conflicts": unresolved_conflicts,
        "raw_text": raw_output,
    }


# Selected concept integrity verification

def verify_selected_concept_integrity(
    selected_concept: SelectedConceptState,
    parsed_script: Dict[str, Any],
    raw_output: str,
) -> None:
    """
    Deterministically verifies that the generated script faithfully represents
    the locked SelectedConceptState foundation without silent drift.

    Checks:
    1. Explicit Concept ID declaration matches selected_concept.concept_id.
    2. Explicit Primary Category declaration matches selected_concept.primary_category.
    3. Explicit Objective declaration matches selected_concept.objective.
    4. Explicit declarations of changed creative foundations are flagged as drift.
    """
    # 1. Concept ID match
    declared_id = parsed_script.get("concept_id")
    if declared_id:
        norm_declared = re.sub(r"[_\-\s]", "", declared_id.lower())
        norm_selected = re.sub(r"[_\-\s]", "", selected_concept.concept_id.lower())
        if norm_declared != norm_selected:
            raise SelectedConceptDriftError(
                f"SELECTED_CONCEPT_DRIFT: Script declared concept ID '{declared_id}' "
                f"which does not match locked concept ID '{selected_concept.concept_id}'."
            )

    # 2. Category match
    declared_cat = parsed_script.get("primary_category", "")
    if declared_cat:
        # Check against locked category
        exp_cat = selected_concept.primary_category.value.upper()
        # Find which category letters are declared
        other_cats = [c for c in ["A", "B", "C"] if c not in exp_cat]
        norm_decl = declared_cat.upper()
        for other in other_cats:
            if f"CATEGORY {other}" in norm_decl or f"CATEGORY_{other}" in norm_decl or norm_decl == other:
                raise SelectedConceptDriftError(
                    f"SELECTED_CONCEPT_DRIFT: Script declared category '{declared_cat}' "
                    f"which deviates from locked category '{selected_concept.primary_category.value}'."
                )

    # 3. Objective match
    declared_obj = parsed_script.get("objective", "")
    if declared_obj:
        norm_decl_obj = normalize_text_for_comparison(declared_obj)
        exp_obj = normalize_text_for_comparison(selected_concept.objective.value)
        other_objs = [
            o for o in ["attention", "retention", "trust", "conversion", "authority", "curiosity"]
            if o != exp_obj
        ]
        # Only trigger if it explicitly matches an opposing objective and not the expected one
        if any(o == norm_decl_obj for o in other_objs) and exp_obj != norm_decl_obj:
            raise SelectedConceptDriftError(
                f"SELECTED_CONCEPT_DRIFT: Script declared objective '{declared_obj}' "
                f"which deviates from locked objective '{selected_concept.objective.value}'."
            )

    # 4. Check for explicit 'changed foundation' or 'altered premise' declarations
    drift_triggers = [
        "changed foundation",
        "changed premise",
        "altered premise",
        "new premise",
        "different concept",
        "switched concept",
        "alternative foundation",
    ]
    norm_raw = normalize_text_for_comparison(raw_output)
    for trigger in drift_triggers:
        if trigger in norm_raw:
            raise SelectedConceptDriftError(
                f"SELECTED_CONCEPT_DRIFT: Script contained explicit creative foundation change trigger: '{trigger}'."
            )


# Critic script evaluation parsing

def _record_script_critic_failure_artifact(raw_output: str) -> Optional[str]:
    """Persists sanitized raw Script Critic response to disk for offline inspection when parsing fails."""
    try:
        debug_dir = Path("sessions")
        debug_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = debug_dir / "script_critic_failure_debug.txt"
        artifact_path.write_text(raw_output, encoding="utf-8")
        return str(artifact_path)
    except Exception:
        return None


_SCRIPT_MACHINE_VERDICTS = {
    "PASS": ("PASS", "PASS"),
    "PASS_WITH_OPTIONAL_OPPORTUNITIES": ("PASS_WITH_OPTIONAL_OPPORTUNITIES", "PASS WITH OPTIONAL OPPORTUNITIES"),
    "REVISE": ("REVISE", "REVISE"),
    "FAIL": ("FAIL", "FAIL"),
}
_SCRIPT_LEGACY_VERDICTS = {
    "PASS": ("PASS", "PASS"),
    "PASS WITH OPTIONAL OPPORTUNITIES": ("PASS_WITH_OPTIONAL_OPPORTUNITIES", "PASS WITH OPTIONAL OPPORTUNITIES"),
    "REVISE": ("REVISE", "REVISE"),
    "FAIL": ("FAIL", "FAIL"),
    "SCRIPT FAILURE": ("FAIL", "FAIL"),
    "BLOCKED": ("FAIL", "FAIL"),
}


def _parse_script_critic_footer(
    raw_output: str,
    ideation_mode: Optional[Union[IdeationMode, str]],
) -> Optional[Tuple[str, str, str, Optional[float], Optional[float]]]:
    footer_m = re.search(
        r"<SCRIPT_CRITIC_RESULT>\s*([^<>]*?)\s*</SCRIPT_CRITIC_RESULT>\s*\Z",
        raw_output,
        re.DOTALL,
    )
    if not footer_m:
        return None
    rows = [line.strip() for line in footer_m.group(1).splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("SCRIPT_CRITIC_RESULT must contain exactly one row.")
    columns = [column.strip().upper() for column in rows[0].split("|")]
    if len(columns) not in {2, 4}:
        raise ValueError("SCRIPT_CRITIC_RESULT row must contain exactly four columns (or two for legacy output).")
    structural_token, fidelity = columns[:2]
    if structural_token not in _SCRIPT_MACHINE_VERDICTS:
        raise ValueError(f"Unsupported structural verdict '{structural_token}'.")
    if fidelity not in {"PASS", "FAIL", "N/A"}:
        raise ValueError(f"Unsupported Core Idea Fidelity '{fidelity}'.")
    directed = (
        ideation_mode == IdeationMode.DIRECTED
        if isinstance(ideation_mode, IdeationMode)
        else str(ideation_mode or "").upper() == IdeationMode.DIRECTED.value
    )
    if directed and fidelity == "N/A":
        raise ValueError("Core Idea Fidelity cannot be N/A in DIRECTED mode.")
    creative_score: Optional[float] = None
    technical_score: Optional[float] = None
    if len(columns) == 4:
        for label, raw_score in (("creative", columns[2]), ("technical", columns[3])):
            if not re.fullmatch(r"(?:10\.0|[0-9]\.\d)", raw_score):
                raise ValueError(f"{label.title()} score must use one decimal place from 0.0 to 10.0.")
        creative_score = float(columns[2])
        technical_score = float(columns[3])
    structural_verdict, verdict_display = _SCRIPT_MACHINE_VERDICTS[structural_token]
    return structural_verdict, verdict_display, fidelity, creative_score, technical_score


def parse_critic_script_evaluation(
    raw_output: str,
    ideation_mode: Optional[Union[IdeationMode, str]] = None,
) -> Dict[str, Any]:
    """
    Deterministically parses Critic Script Evaluation output.

    Supported structural verdicts:
    - PASS
    - PASS WITH OPTIONAL OPPORTUNITIES
    - REVISE
    - FAIL / SCRIPT FAILURE / BLOCKED

    Fails closed with CriticScriptOutputInvalidError if no safely parseable verdict exists.
    """
    if not raw_output or not raw_output.strip():
        raise CriticScriptOutputInvalidError(
            "CRITIC_SCRIPT_OUTPUT_INVALID: Critic output was empty.",
            raw_output=raw_output,
        )

    footer_error: Optional[ValueError] = None
    try:
        footer_result = _parse_script_critic_footer(raw_output, ideation_mode)
    except ValueError as exc:
        footer_result = None
        footer_error = exc

    verdict_m = None
    if footer_result is None:
        # Backward-compatible search for an explicitly labelled markdown verdict.
        verdict_m = re.search(
            r"(?mi)(?:FINAL\s+VERDICT|STRUCTURAL\s+VERDICT|VERDICT)\s*[:\-–—]?\s*[*_`\"]*(PASS\s+WITH\s+OPTIONAL\s+OPPORTUNITIES|PASS|REVISE|FAIL|SCRIPT\s+FAILURE|BLOCKED)\b[*_`\"]*",
            raw_output,
        )
    if footer_result is None and not verdict_m:
        # Fallback 1: scan within the FINAL VERDICT section
        sec_m = re.search(
            r"(?mi)^#+\s*(?:\d+[\.\)]\s*)?(?:FINAL\s+VERDICT|STRUCTURAL\s+VERDICT|VERDICT).*?\n(.*?)(?=\n#+|\Z)",
            raw_output,
            re.DOTALL,
        )
        if sec_m:
            sec_text = sec_m.group(1).strip()
            fb_m = re.search(
                r"(?mi)^[*\s-]*[*_`\"]*(PASS\s+WITH\s+OPTIONAL\s+OPPORTUNITIES|PASS|REVISE|FAIL|SCRIPT\s+FAILURE|BLOCKED)\b[*_`\"]*",
                sec_text,
            )
            if fb_m:
                verdict_m = fb_m

        # Fallback 2: line scan
        if not verdict_m:
            verdict_fallback = re.search(
                r"(?mi)^[*\s-]*(?:VERDICT|FINAL\s+VERDICT)\s*[:\-–—]?\s*[*_`\"]*(PASS\s+WITH\s+OPTIONAL\s+OPPORTUNITIES|PASS|REVISE|FAIL|SCRIPT\s+FAILURE|BLOCKED)\b[*_`\"]*",
                raw_output,
            )
            if verdict_fallback:
                verdict_m = verdict_fallback
            else:
                artifact_path = _record_script_critic_failure_artifact(raw_output)
                detail = f" {footer_error}" if footer_error else ""
                raise CriticScriptOutputInvalidError(
                    f"CRITIC_SCRIPT_OUTPUT_INVALID: Could not deterministically parse a supported structural verdict.{detail}",
                    raw_output=raw_output,
                    debug_artifact_path=artifact_path,
                )

    if footer_result is not None:
        structural_verdict, verdict_display, footer_fidelity, creative_score, technical_score = footer_result
    else:
        raw_verdict = re.sub(r"\s+", " ", verdict_m.group(1).strip().upper())
        structural_verdict, verdict_display = _SCRIPT_LEGACY_VERDICTS[raw_verdict]
        footer_fidelity = None
        creative_score = None
        technical_score = None

    def _section(*names: str) -> str:
        label = "|".join(re.escape(name) for name in names)
        match = re.search(
            rf"(?mi)^#+\s*(?:\d+[\.\)]\s*)?(?:{label}).*?\n(.*?)(?=\n#+|\n<SCRIPT_CRITIC_RESULT>|\Z)",
            raw_output,
            re.DOTALL,
        )
        return match.group(1).strip() if match else "None identified."

    # Extract structural issues / problems
    prob_m = re.search(
        r"(?mi)^#+\s*(?:\d+[\.\)]\s*)?(?:STRUCTURAL\s+PROBLEMS|STRUCTURAL\s+ISSUES|AREAS\s+FOR\s+IMPROVEMENT|CRITICISMS).*?\n(.*?)(?=\n#+|\n<SCRIPT_CRITIC_RESULT>|\Z)",
        raw_output,
        re.DOTALL,
    )
    problems_text = prob_m.group(1).strip() if prob_m else "None identified."

    # Extract optional opportunities
    opt_m = re.search(
        r"(?mi)^#+\s*(?:\d+[\.\)]\s*)?(?:OPTIONAL\s+OPPORTUNITIES|OPPORTUNITIES).*?\n(.*?)(?=\n#+|\n<SCRIPT_CRITIC_RESULT>|\Z)",
        raw_output,
        re.DOTALL,
    )
    opportunities_text = opt_m.group(1).strip() if opt_m else "None identified."

    # Parse structural issues into list
    structural_issues_list: List[str] = []
    if problems_text and problems_text.lower() not in {"none", "none identified", "none."}:
        for line in problems_text.splitlines():
            clean_l = line.strip().lstrip("-*• 0123456789.)").strip()
            if clean_l and len(clean_l) > 3:
                structural_issues_list.append(clean_l)

    # Parse core idea fidelity for DIRECTED ideation audits
    fidelity_m = re.search(
        r"(?mi)(?:CORE\s+IDEA\s+FIDELITY|FIDELITY)[\s\*]*[:\-–—]?[\s\*]*(PASS|FAIL)",
        raw_output,
    )
    core_idea_fidelity = footer_fidelity or (fidelity_m.group(1).upper() if fidelity_m else None)

    if creative_score is None:
        score_m = re.search(r"(?mi)CREATIVE\s+EFFECTIVENESS\s*[:\-–—]?\s*(10\.0|[0-9]\.\d)\s*/\s*10", raw_output)
        creative_score = float(score_m.group(1)) if score_m else None
    if technical_score is None:
        score_m = re.search(r"(?mi)TECHNICAL\s*/\s*PRODUCTION\s+INTEGRITY\s*[:\-–—]?\s*(10\.0|[0-9]\.\d)\s*/\s*10", raw_output)
        technical_score = float(score_m.group(1)) if score_m else None

    return {
        "structural_verdict": structural_verdict,
        "verdict_display": verdict_display,
        "core_idea_fidelity": core_idea_fidelity,
        "structural_problems": problems_text,
        "structural_issues_list": structural_issues_list,
        "optional_opportunities": opportunities_text,
        "creative_effectiveness_score": creative_score,
        "technical_production_integrity_score": technical_score,
        "strongest_parts": _section("STRONGEST PARTS"),
        "creative_problems": _section("CREATIVE PROBLEMS AND VIEWER PSYCHOLOGY", "CREATIVE PROBLEMS"),
        "revision_direction": _section("REVISION DIRECTION"),
        "technical_issues": _section("TECHNICAL / PRODUCTION ISSUES", "TECHNICAL ISSUES"),
        "reference_execution": _section("REFERENCE EXECUTION"),
        "raw_text": raw_output,
    }


# Creator script revision context builder

def build_creator_script_revision_context(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    original_script: str,
    critic_feedback: str,
    unresolved_issues: Sequence[str],
    references: Optional[Sequence[RetrievedReference]] = None,
    project_root: Optional[Union[str, Path]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    user_feedback: Optional[str] = None,
    previous_iterations: Optional[Sequence[ScriptIteration]] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Creator Agent in Script Revision Mode.

    Enforces:
    - Verified Creator specification as system prompt.
    - Locked selected concept foundation (must be preserved).
    - Verbatim Critic structural feedback.
    - Audit log of unresolved conflicts.
    - Reference mechanisms (mechanism-only).
    - Feedback-disposition instruction (ACCEPT, PARTIALLY ACCEPT, REJECT).
    - Directed anchors preservation if in DIRECTED ideation mode.
    """
    system_prompt = load_agent_spec("creator", project_root=project_root)

    ref_block = format_reference_mechanisms(references) if references else ""

    unresolved_text = "\n".join([f"  - {i}" for i in unresolved_issues]) if unresolved_issues else "  - None identified"
    feedback_text = (user_feedback or "").strip() or "No additional human feedback was provided."
    history_parts: List[str] = []
    for iteration in list(previous_iterations or [])[:-1]:
        history_parts.extend([
            f"### Prior Version {iteration.version}",
            iteration.creator_script.get("raw_text", ""),
            "#### Critic evaluation",
            iteration.critic_evaluation.get("raw_text", ""),
        ])
    history_text = "\n\n".join(part for part in history_parts if part.strip()) or "No earlier versions before the current script."

    prompt_parts = [
        "# CREATOR INTAKE: SCRIPT REVISION",
        f"- **Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        "",
        "## LOCKED SELECTED CONCEPT FOUNDATION (DO NOT ALTER)",
        f"- **Concept ID:** {selected_concept.concept_id}",
        f"- **Concept Name:** {selected_concept.concept_name}",
        f"- **Primary Category:** {selected_concept.primary_category.value}",
        f"- **Psychological Objective:** {selected_concept.objective.value}",
        f"- **Core Premise:** {selected_concept.premise}",
        f"- **Hook Mechanism:** {selected_concept.hook_mechanism}",
        f"- **Payoff:** {selected_concept.payoff}",
    ]

    if creative_direction and creative_direction.ideation_mode == IdeationMode.DIRECTED:
        prompt_parts.extend([
            "",
            "## DIRECTED IDEATION ANCHORS (MUST PRESERVE)",
            f"- **Ideation Mode:** DIRECTED",
            f"- **Core Idea:** {creative_direction.core_idea}",
        ])
        if creative_direction.must_preserve:
            prompt_parts.append(f"- **Must Preserve:** {', '.join(creative_direction.must_preserve)}")
        if creative_direction.desired_hook:
            prompt_parts.append(f"- **Desired Hook:** {creative_direction.desired_hook}")
        if creative_direction.desired_ending:
            prompt_parts.append(f"- **Desired Ending:** {creative_direction.desired_ending}")
        if creative_direction.must_avoid:
            prompt_parts.append(f"- **Must Avoid:** {', '.join(creative_direction.must_avoid)}")

    prompt_parts.extend([
        "",
        "## VERBATIM CRITIC STRUCTURAL FEEDBACK",
        critic_feedback.strip(),
        "",
        "## LATEST HUMAN FEEDBACK (HIGHER PRIORITY THAN CRITIC ADVICE)",
        feedback_text,
        "",
        "## UNRESOLVED FACTUAL / ASSET ISSUES",
        unresolved_text,
        "",
        "## ORIGINAL SCRIPT DRAFT",
        original_script.strip(),
        "",
        "## RELEVANT PRIOR ITERATION HISTORY",
        history_text,
    ])

    if ref_block:
        prompt_parts.extend(["", ref_block])

    prompt_parts.extend([
        "",
        "## REVISION INSTRUCTIONS",
        "Resolve instruction conflicts in this order:",
        "1. Hard factual, provenance, and asset truth constraints.",
        "2. Latest human feedback.",
        "3. Locked core idea, selected concept, and must-preserve anchors.",
        "4. Critic diagnosis.",
        "5. Retrieved reference guidance.",
        "6. Creator discretion.",
        "Human feedback overrides Critic advice, but it can never turn an unverified fact or unavailable asset into a verified one.",
        "Revise the complete script; do not include a recommendation or self-rating.",
        "Re-output the complete revised script with hook, beats, dialogue/VO, supers, visuals, payoff, CTA, provenance notes, and asset status.",
    ])

    user_prompt = "\n".join(prompt_parts)
    return system_prompt, user_prompt


# Script loop controller (revision gating & orchestration)

def sanitize_script_for_critic(script_text: str) -> str:
    """
    Sanitizes Creator script output before submitting to Critic for evaluation.

    INVARIANT:
    Anchoring prevention removes evaluation metadata, never the creative artifact being evaluated.

    Removes ONLY explicit metadata sections and lines:
    - CREATOR RECOMMENDATION:
    - CREATOR SELF-RATING:
    - SELF-RATING:
    - RECOMMENDED VERSION:
    - #+ (Creator )?Recommendation
    - #+ (Creator )?Self[- ]Evaluation

    NEVER removes ordinary creative/script text merely because it contains words
    such as 'best', 'better', 'recommend', 'strongest', 'favorite', or 'superior'.
    Does not mutate Hook, Dialogue/VO, On-Screen Text, Visual Actions, Payoff, or CTA.
    """
    if not script_text or not script_text.strip():
        return ""

    text = script_text

    # 1. Section-level metadata removal:
    # Remove markdown headings for Recommendation or Self-Evaluation and their content up to next heading
    section_patterns = [
        re.compile(r"(?mi)^#+\s*(?:Creator\s+)?Recommend(?:ation|ed\s+Version|ed\s+Direction).*?(?=\n#+\s+[^\n]+|\Z)", re.DOTALL),
        re.compile(r"(?mi)^#+\s*(?:Creator\s+)?Self[- ](?:Evaluation|Rating|Assessment).*?(?=\n#+\s+[^\n]+|\Z)", re.DOTALL),
    ]
    for sp in section_patterns:
        text = sp.sub("", text)

    # 2. Line-level metadata removal:
    # Explicit metadata markers ONLY
    metadata_line_pattern = re.compile(
        r"(?mi)^[*\s-]*\**\s*(?:CREATOR\s+RECOMMENDATION|RECOMMENDED\s+VERSION|RECOMMENDED\s+DIRECTION|CREATOR\s+SELF[- ]RATING|SELF[- ]RATING|CREATOR\s+ASSESSMENT)\s*\**\s*[:\-–—].*$",
    )
    text = metadata_line_pattern.sub("", text)

    # Clean up excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text


def _parse_script_critic_with_repair(
    critic_result: AgentExecutionResult,
    executor: ModelExecutor,
    creative_direction: Optional[CreativeDirection],
) -> Dict[str, Any]:
    """Parses once, then performs at most one format-only Critic repair."""
    ideation_mode = creative_direction.ideation_mode if creative_direction else IdeationMode.OPEN
    try:
        return parse_critic_script_evaluation(
            critic_result.raw_output,
            ideation_mode=ideation_mode,
        )
    except CriticScriptOutputInvalidError as initial_error:
        repair = run_critic_script_verdict_repair(
            raw_evaluation=critic_result.raw_output,
            executor=executor,
            system_prompt=critic_result.system_prompt,
            creative_direction=creative_direction,
        )
        combined_output = f"{critic_result.raw_output.rstrip()}\n\n{repair.raw_output.strip()}"
        try:
            return parse_critic_script_evaluation(
                combined_output,
                ideation_mode=ideation_mode,
            )
        except CriticScriptOutputInvalidError:
            raise initial_error


def run_script_loop(
    state: OrchestratorState,
    executor: ModelExecutor,
    references: Optional[Sequence[RetrievedReference]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> ScriptPipelineResult:
    """Generate one script, obtain one Critic diagnosis, and stop for human review."""
    validate_script_loop_entry(state)
    brief = state.content_brief
    selected_concept = state.selected_concept_state
    if references is None:
        references = state.retrieved_references
    state.pipeline_stage = PipelineStage.SCRIPT_GENERATION
    creator_first_pass = run_creator_script_generation(
        brief=brief,
        selected_concept=selected_concept,
        executor=executor,
        references=references,
        project_root=project_root,
        creative_direction=state.creative_direction,
    )
    current_script_raw = creator_first_pass.raw_output
    parsed_script = parse_creator_script(current_script_raw, brief=brief, selected_concept=selected_concept)
    verify_selected_concept_integrity(selected_concept, parsed_script, current_script_raw)
    state.pipeline_stage = PipelineStage.CRITIC_SCRIPT_EVALUATION
    critic_first_pass = run_critic_script_evaluation(
        brief=brief,
        selected_concept=selected_concept,
        candidate_script=sanitize_script_for_critic(current_script_raw),
        executor=executor,
        references=references,
        project_root=project_root,
        creative_direction=state.creative_direction,
    )
    parsed_critic = _parse_script_critic_with_repair(
        critic_result=critic_first_pass,
        executor=executor,
        creative_direction=state.creative_direction,
    )
    iteration = ScriptIteration(
        version=1,
        creator_script=parsed_script,
        critic_evaluation=parsed_critic,
    )
    state.script_loop = ScriptLoopState(
        iteration_count=0,
        creator_script=parsed_script,
        critic_script_evaluation=parsed_critic,
        iterations=[iteration],
    )
    state.pipeline_stage = PipelineStage.SCRIPT_REVIEW
    state.readiness_matrix.script_status = ScriptStatus.DIRECTION_SCRIPT
    state.readiness_matrix.publication_status = PublicationStatus.NOT_READY
    return ScriptPipelineResult(
        state=state,
        script_package=current_script_raw,
        final_script=parsed_script,
        critic_evaluation=parsed_critic,
        resolutions=[],
        blocking_reasons=["Awaiting explicit human script approval."],
        creator_call_count=1,
        critic_call_count=1,
        creator_first_pass=creator_first_pass,
        critic_first_pass=critic_first_pass,
        requires_human_input=True,
    )


def run_script_revision(
    state: OrchestratorState,
    executor: ModelExecutor,
    user_feedback: Optional[str] = None,
    references: Optional[Sequence[RetrievedReference]] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> ScriptPipelineResult:
    """Create and evaluate exactly one human-requested revision, preserving all versions."""
    if state.pipeline_stage != PipelineStage.SCRIPT_REVIEW or not state.script_loop.iterations:
        raise ScriptContextInvalidError("SCRIPT_CONTEXT_INVALID: Script revision requires an existing SCRIPT_REVIEW iteration.")
    brief = state.content_brief
    selected_concept = state.selected_concept_state
    references = state.retrieved_references if references is None else references
    current = state.script_loop.iterations[-1]
    state.pipeline_stage = PipelineStage.SCRIPT_REVISION
    rev_sys_prompt, rev_user_prompt = build_creator_script_revision_context(
        brief=brief,
        selected_concept=selected_concept,
        original_script=current.creator_script.get("raw_text", ""),
        critic_feedback=current.critic_evaluation.get("raw_text", ""),
        unresolved_issues=current.creator_script.get("unresolved_conflicts", []),
        references=references,
        project_root=project_root,
        creative_direction=state.creative_direction,
        user_feedback=user_feedback,
        previous_iterations=state.script_loop.iterations,
    )
    rev_raw = executor.execute(prompt=rev_user_prompt, system_prompt=rev_sys_prompt)
    creator_revision = AgentExecutionResult(
        role="creator", raw_output=rev_raw, system_prompt=rev_sys_prompt, user_prompt=rev_user_prompt,
        metadata={"concept_id": selected_concept.concept_id, "revision": current.version},
    )
    revised_script = parse_creator_script(rev_raw, brief=brief, selected_concept=selected_concept)
    verify_selected_concept_integrity(selected_concept, revised_script, rev_raw)
    state.pipeline_stage = PipelineStage.CRITIC_SCRIPT_EVALUATION
    critic_result = run_critic_script_evaluation(
        brief=brief, selected_concept=selected_concept,
        candidate_script=sanitize_script_for_critic(rev_raw), executor=executor,
        references=references, project_root=project_root, creative_direction=state.creative_direction,
    )
    revised_critic = _parse_script_critic_with_repair(critic_result, executor, state.creative_direction)
    version = current.version + 1
    state.script_loop.iterations.append(ScriptIteration(
        version=version,
        creator_script=revised_script,
        critic_evaluation=revised_critic,
        user_feedback=user_feedback,
        created_from_version=current.version,
    ))
    state.script_loop.iteration_count = version - 1
    state.script_loop.creator_script = revised_script
    state.script_loop.critic_script_evaluation = revised_critic
    state.script_loop.approved_version = None
    state.pipeline_stage = PipelineStage.SCRIPT_REVIEW
    return ScriptPipelineResult(
        state=state, script_package=rev_raw, final_script=revised_script,
        critic_evaluation=revised_critic, resolutions=[],
        blocking_reasons=["Awaiting explicit human script approval."],
        creator_call_count=1, critic_call_count=1,
        creator_revision=creator_revision, critic_verification=critic_result,
        requires_human_input=True,
    )


def approve_script_iteration(state: OrchestratorState) -> ScriptPipelineResult:
    """Approve the latest creative version and invoke the existing deterministic readiness workflow."""
    if state.pipeline_stage != PipelineStage.SCRIPT_REVIEW or not state.script_loop.iterations:
        raise ScriptContextInvalidError("SCRIPT_CONTEXT_INVALID: Script approval requires an existing SCRIPT_REVIEW iteration.")
    selected_concept = state.selected_concept_state
    approved = state.script_loop.iterations[-1]
    final_script = approved.creator_script
    final_critic = approved.critic_evaluation
    final_script_raw = final_script.get("raw_text", "")
    state.script_loop.approved_version = approved.version
    state.pipeline_stage = PipelineStage.PLACEHOLDER_RESOLUTION
    resolutions = resolve_placeholders(
        brief=state.content_brief, selected_concept=selected_concept, script_text=final_script_raw,
        script_provenance=final_script.get("provenance_items", []),
        unresolved_issues=final_script.get("unresolved_conflicts", []),
    )
    # Creative approval is human authority. Existing deterministic truth/asset checks remain authoritative.
    script_status, _pub_status, blocking_reasons, readiness_matrix = evaluate_readiness_gate(
        critic_verdict="PASS", critic_structural_issues=[], concept_integrity_intact=True,
        resolutions=resolutions, provenance_items=final_script.get("provenance_items", []),
        asset_items=final_script.get("asset_items", []), unresolved_issues=final_script.get("unresolved_conflicts", []),
        script_text=final_script_raw, brief=state.content_brief,
    )
    if state.creative_direction and state.creative_direction.ideation_mode == IdeationMode.DIRECTED:
        if final_critic.get("core_idea_fidelity") == "FAIL":
            drift_reason = "CORE_IDEA_DRIFT: Script abandoned supplied core idea."
            if drift_reason not in blocking_reasons:
                blocking_reasons.append(drift_reason)
            script_status = ScriptStatus.DIRECTION_SCRIPT
            readiness_matrix.script_status = script_status
    state.pipeline_stage = PipelineStage.READY_TO_SHOOT if script_status == ScriptStatus.READY_TO_SHOOT else PipelineStage.PLACEHOLDER_RESOLUTION
    readiness_matrix.script_status = script_status
    readiness_matrix.publication_status = PublicationStatus.NOT_READY
    state.readiness_matrix = readiness_matrix
    state.script_loop.placeholder_resolutions = [item.to_dict() for item in resolutions]
    script_package = format_final_script_package(
        selected_concept=selected_concept, final_script=final_script, critic_evaluation=final_critic,
        provenance_items=final_script.get("provenance_items", []), asset_items=final_script.get("asset_items", []),
        placeholder_resolutions=resolutions, script_status=script_status,
        publication_status=PublicationStatus.NOT_READY, blocking_reasons=blocking_reasons,
        unresolved_issues=final_script.get("unresolved_conflicts", []),
    )
    return ScriptPipelineResult(
        state=state, script_package=script_package, final_script=final_script,
        critic_evaluation=final_critic, resolutions=resolutions, blocking_reasons=blocking_reasons,
        requires_human_input=script_status != ScriptStatus.READY_TO_SHOOT,
    )
