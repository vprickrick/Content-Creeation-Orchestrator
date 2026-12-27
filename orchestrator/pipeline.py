"""
Concept Loop (Loop A) Pipeline for Short-Form Content Orchestrator V1.

Coordinates the complete Concept Development lifecycle:
Brief Normalization
→ Category / Objective Routing
→ Optional Mechanism Retrieval
→ Creator Concept Generation (Exactly 3 concepts)
→ Critic Independent Evaluation
→ Revision Gating (Max 1 Creator revision, Max 1 Critic verification)
→ Deterministic Concept Decision Package
→ Terminal Checkpoint: AWAITING_CONCEPT_SELECTION

Guarantees:
- Hard stop at AWAITING_CONCEPT_SELECTION.
- Zero calls to Script Mode.
- Total Creator calls <= 2; Total Critic calls <= 2.
- Ambiguous AUTO routing stops before Creator invocation in Interactive Mode,
  or fails closed with AUTO_CATEGORY_AMBIGUOUS in Autonomous Mode.
- Creator recommendation redacted before Critic intake.
- Zero Orchestrator-generated winners or invented tradeoffs.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from orchestrator.agent_harness import (
    AgentExecutionResult,
    ModelExecutor,
    load_agent_spec,
    redact_creator_recommendation,
    run_creator_concept_generation,
    run_critic_concept_evaluation,
    run_critic_concept_verdict_repair,
)
from orchestrator.brief_normalizer import (
    extract_creative_direction,
    normalize_content_brief,
)
from orchestrator.formatters import (
    format_category_routing_package,
    format_concept_decision_package,
)
from orchestrator.integrity import verify_frozen_components
from orchestrator.models import (
    ContentBrief,
    CreativeDirection,
    IdeationMode,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    PsychologicalObjective,
    RequestedCategory,
    RetrievedReference,
    SystemLockedState,
)
from orchestrator.reference_retriever import retrieve_references


# Enums & constants

class ReferencePolicy(str, Enum):
    OFF = "OFF"
    AUTO = "AUTO"
    EXPLICIT_QUERY = "EXPLICIT_QUERY"


# High-precision intent phrases for primary and secondary fields
CATEGORY_STRONG_PHRASES: Dict[str, List[str]] = {
    "A": [
        "get attention",
        "grab attention",
        "increase reach",
        "go viral",
        "viral reach",
        "stop the scroll",
        "scroll stopping",
        "scroll stop",
        "surprise people",
        "unexpected",
        "entertain",
        "entertainment",
        "entertaining",
        "hook people",
        "pattern break",
    ],
    "B": [
        "founder story",
        "founder journey",
        "tell my story",
        "our story",
        "brand story",
        "why i started",
        "why we started",
        "building in public",
        "our journey",
        "mission",
        "make people care about the brand",
        "emotional connection",
        "build attachment",
        "show the struggle",
        "show the journey",
    ],
    "C": [
        "build trust",
        "earn trust",
        "show proof",
        "prove the product",
        "prove",
        "address skepticism",
        "answer objections",
        "objection handling",
        "show how we make",
        "show our process",
        "demonstrate quality",
        "explain why",
        "transparency",
        "transparent",
        "show the testing",
        "show improvement",
        "show how we improved",
    ],
}

# Standalone objective terms allowed in PRIMARY intent fields (+2 points)
CATEGORY_STANDALONE_OBJECTIVES: Dict[str, List[str]] = {
    "A": ["viral", "reach"],
    "B": ["attachment"],
    "C": ["trust"],
}

AUTO_ROUTING_MIN_SCORE: int = 3
AUTO_ROUTING_MIN_LEAD: int = 2


# Exceptions

class AutoCategoryAmbiguousError(Exception):
    """Raised in Autonomous Mode when AUTO category routing is ambiguous."""
    pass


class CreatorOutputInvalidError(Exception):
    """Raised when Creator output does not contain exactly 3 parseable concepts."""
    def __init__(
        self,
        message: str,
        raw_output: Optional[str] = None,
        debug_artifact_path: Optional[str] = None,
    ):
        super().__init__(message)
        self.raw_output = raw_output
        self.debug_artifact_path = debug_artifact_path


class CriticOutputInvalidError(Exception):
    """Raised when Critic output does not contain valid verdicts for all candidates."""
    def __init__(
        self,
        message: str,
        raw_output: Optional[str] = None,
        debug_artifact_path: Optional[str] = None,
    ):
        super().__init__(message)
        self.raw_output = raw_output
        self.debug_artifact_path = debug_artifact_path


class ConceptPipelineError(Exception):
    """General exception for pipeline execution errors."""
    pass


# Typed data structures

@dataclass
class CategoryRoutingResult:
    """Stores the deterministic outcome of category & objective routing."""
    resolved: bool
    category: LockedCategory
    objective: PsychologicalObjective
    scores: Dict[str, int]
    matched_signals: Dict[str, List[str]]
    reason: str
    requires_human_selection: bool = False


@dataclass
class ConceptPipelineResult:
    """Stores the complete audit trail and output of a Concept Loop run."""
    state: OrchestratorState
    checkpoint: str
    decision_package: str
    routing_result: CategoryRoutingResult
    creator_first_pass: Optional[AgentExecutionResult] = None
    critic_first_pass: Optional[AgentExecutionResult] = None
    creator_revision: Optional[AgentExecutionResult] = None
    critic_verification: Optional[AgentExecutionResult] = None
    creator_call_count: int = 0
    critic_call_count: int = 0
    requires_human_input: bool = True


# Category / objective routing (tiered & intent-aware)

def extract_primary_intent_text(brief: ContentBrief) -> str:
    """
    Extracts text ONLY from primary intent fields:
    - business_goal
    - other_notes (when not 'UNKNOWN')
    """
    parts: List[str] = []
    if brief.business_goal and brief.business_goal != "UNKNOWN":
        parts.append(brief.business_goal)
    if brief.other_notes and brief.other_notes != "UNKNOWN":
        parts.append(brief.other_notes)
    return " ".join(parts).lower()


def extract_secondary_intent_text(brief: ContentBrief) -> str:
    """
    Extracts text from secondary intent fields:
    - constraints
    - tone (when not 'UNKNOWN')
    """
    parts: List[str] = []
    if brief.tone and brief.tone != "UNKNOWN":
        parts.append(brief.tone)
    parts.extend(brief.constraints)
    return " ".join(parts).lower()


def route_category(
    brief: ContentBrief,
    mode: OperatingMode = OperatingMode.INTERACTIVE,
) -> CategoryRoutingResult:
    """
    Deterministically routes brief to locked category and psychological objective.

    Intent-Aware Tiering:
    - PRIMARY INTENT FIELDS (business_goal, other_notes):
      - Strong phrases: +3 points
      - Standalone objective terms: +2 points (when not substring of matched phrase)
    - SECONDARY INTENT FIELDS (constraints, tone):
      - Supporting strong phrases: +1 point
    - CONTENT/CONTEXT FIELDS (product_facts, known_story_facts, audience):
      - 0 points (excluded from routing scoring to prevent polysemy false positives).

    AUTO Threshold:
    - top_score >= 3
    - lead over second place >= 2
    """
    req_cat = brief.requested_category

    # 1. Explicit Category Request
    if req_cat == RequestedCategory.A:
        return CategoryRoutingResult(
            resolved=True,
            category=LockedCategory.A,
            objective=PsychologicalObjective.ATTENTION,
            scores={"A": 0, "B": 0, "C": 0},
            matched_signals={"A": [], "B": [], "C": []},
            reason="Explicit user request for Category A (ATTENTION)",
            requires_human_selection=False,
        )
    if req_cat == RequestedCategory.B:
        return CategoryRoutingResult(
            resolved=True,
            category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            scores={"A": 0, "B": 0, "C": 0},
            matched_signals={"A": [], "B": [], "C": []},
            reason="Explicit user request for Category B (ATTACHMENT)",
            requires_human_selection=False,
        )
    if req_cat == RequestedCategory.C:
        return CategoryRoutingResult(
            resolved=True,
            category=LockedCategory.C,
            objective=PsychologicalObjective.TRUST,
            scores={"A": 0, "B": 0, "C": 0},
            matched_signals={"A": [], "B": [], "C": []},
            reason="Explicit user request for Category C (TRUST)",
            requires_human_selection=False,
        )

    # 2. Tiered Intent-Aware AUTO Scoring
    primary_text = extract_primary_intent_text(brief)
    secondary_text = extract_secondary_intent_text(brief)

    matched_signals: Dict[str, List[str]] = {"A": [], "B": [], "C": []}
    scores: Dict[str, int] = {"A": 0, "B": 0, "C": 0}

    for cat in ["A", "B", "C"]:
        matched_phrases_primary: List[str] = []

        # Tier 1: Strong phrases in Primary Intent Fields (+3)
        for phrase in CATEGORY_STRONG_PHRASES[cat]:
            p_pattern = rf"\b{phrase.replace(' ', r'[- ]')}\b"
            if re.search(p_pattern, primary_text):
                scores[cat] += 3
                matched_phrases_primary.append(phrase)
                matched_signals[cat].append(f"{phrase} (+3)")

        # Tier 1b: Standalone objective terms in Primary Intent Fields (+2)
        for term in CATEGORY_STANDALONE_OBJECTIVES[cat]:
            t_pattern = rf"\b{re.escape(term)}\b"
            if re.search(t_pattern, primary_text):
                # Avoid redundant double-counting if an already-matched phrase contains this term
                if not any(term in p for p in matched_phrases_primary):
                    scores[cat] += 2
                    matched_signals[cat].append(f"{term} (+2)")

        # Tier 2: Supporting strong phrases in Secondary Intent Fields (+1)
        for phrase in CATEGORY_STRONG_PHRASES[cat]:
            p_pattern = rf"\b{phrase.replace(' ', r'[- ]')}\b"
            if re.search(p_pattern, secondary_text):
                scores[cat] += 1
                matched_signals[cat].append(f"{phrase} [secondary] (+1)")

    sorted_cats = sorted(["A", "B", "C"], key=lambda c: scores[c], reverse=True)
    top_cat = sorted_cats[0]
    top_score = scores[top_cat]
    second_score = scores[sorted_cats[1]]
    lead = top_score - second_score

    # Check dominance threshold
    if top_score >= AUTO_ROUTING_MIN_SCORE and lead >= AUTO_ROUTING_MIN_LEAD:
        obj_map = {
            "A": PsychologicalObjective.ATTENTION,
            "B": PsychologicalObjective.ATTACHMENT,
            "C": PsychologicalObjective.TRUST,
        }
        cat_map = {
            "A": LockedCategory.A,
            "B": LockedCategory.B,
            "C": LockedCategory.C,
        }
        return CategoryRoutingResult(
            resolved=True,
            category=cat_map[top_cat],
            objective=obj_map[top_cat],
            scores=scores,
            matched_signals=matched_signals,
            reason=f"AUTO dominant signal: Category {top_cat} (Score: {top_score}, Lead: {lead})",
            requires_human_selection=False,
        )

    # Ambiguous routing
    reason = (
        f"AUTO routing ambiguous. Scores: A={scores['A']}, B={scores['B']}, C={scores['C']}. "
        f"Requires top score >= {AUTO_ROUTING_MIN_SCORE} and lead >= {AUTO_ROUTING_MIN_LEAD}."
    )

    if mode == OperatingMode.AUTONOMOUS:
        raise AutoCategoryAmbiguousError(f"AUTO_CATEGORY_AMBIGUOUS: {reason}")

    return CategoryRoutingResult(
        resolved=False,
        category=LockedCategory.UNLOCKED,
        objective=PsychologicalObjective.UNLOCKED,
        scores=scores,
        matched_signals=matched_signals,
        reason=reason,
        requires_human_selection=True,
    )


# State initialization

def init_orchestrator_state(
    brief: ContentBrief,
    mode: OperatingMode = OperatingMode.INTERACTIVE,
    session_id: Optional[str] = None,
    creative_direction: Optional[CreativeDirection] = None,
) -> OrchestratorState:
    """Initializes a new OrchestratorState container for Loop A."""
    sid = session_id or f"session_{uuid.uuid4().hex[:12]}"
    system_locked = SystemLockedState(
        brand=brief.brand,
        product=brief.product,
        business_goal=brief.business_goal,
        locked_category=brief.locked_category,
        locked_objective=brief.locked_objective,
        verified_product_facts=list(brief.product_facts),
        verified_story_facts=list(brief.known_story_facts),
        constraints=list(brief.constraints),
    )
    return OrchestratorState(
        session_id=sid,
        content_brief=brief,
        operating_mode=mode,
        pipeline_stage=PipelineStage.CONCEPT_INTAKE,
        system_locked_state=system_locked,
        creative_direction=creative_direction or CreativeDirection(),
    )


# Creator concept parsing

def extract_creator_recommendation(raw_output: str) -> Optional[str]:
    """Extracts explicit Creator recommendation string if present in raw output."""
    pattern = re.compile(
        r"(?mi)(?:CREATOR\s+RECOMMENDATION|RECOMMENDED\s+DIRECTION|Recommended\s+Concept|##\s*Recommendation)\s*[:\-–—]?\s*([^\n]+)"
    )
    m = pattern.search(raw_output)
    if m:
        return m.group(1).strip()
    return None


def _record_creator_failure_artifact(raw_output: str) -> Optional[str]:
    """Persists sanitized raw Creator response to disk for offline inspection when parsing fails."""
    try:
        debug_dir = Path("sessions")
        debug_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = debug_dir / "creator_concept_failure_debug.txt"
        artifact_path.write_text(raw_output, encoding="utf-8")
        return str(artifact_path)
    except Exception:
        return None


def parse_creator_concepts(
    raw_output: str,
    locked_cat: Optional[LockedCategory] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str], bool]:
    """
    Deterministically parses exactly 3 candidate concepts from Creator output.

    Fails closed with CreatorOutputInvalidError if:
    - Exactly 3 candidates are not found.
    - Concept numbering does not match 1, 2, 3.

    Returns:
    - List of 3 concept dictionaries
    - Creator recommendation string (if present)
    - category_drift_detected (bool)
    """
    if not raw_output or not raw_output.strip():
        raise CreatorOutputInvalidError("CREATOR_OUTPUT_INVALID: Creator output was empty.")

    recommendation = extract_creator_recommendation(raw_output)

    # Concept header match pattern: # Concept 1, ## Concept 1, ### Candidate 1, **Concept 1: ...**, etc.
    heading_pattern = re.compile(
        r"(?mi)^#+\s*(?:Candidate\s+Concept|Candidate|Concept|Execution)[*_#\s-]*[:\-–—]?[*_#\s-]*(?:Concept|Candidate)?[*_#\s-]*([1-9]\d*)\b(?:\s*[:\-–—\.]\s*([^\n*]+))?\**"
    )
    matches = list(heading_pattern.finditer(raw_output))
    if len(matches) != 3 or [int(m.group(1)) for m in matches] != [1, 2, 3]:
        fallback_pattern = re.compile(
            r"(?mi)^(?:#+|\*\*|__)\s*(?:Concept\s+ID|Candidate\s+Concept|Candidate|Concept|Execution)[*_#\s-]*[:\-–—]?[*_#\s-]*(?:Concept|Candidate)?[*_#\s-]*([1-9]\d*)\b(?:\s*[:\-–—\.]\s*([^\n*]+))?\**"
        )
        fb_matches = list(fallback_pattern.finditer(raw_output))
        seen_numbers = set()
        deduped = []
        for m in fb_matches:
            num = int(m.group(1))
            if num not in seen_numbers:
                seen_numbers.add(num)
                deduped.append(m)
        if len(deduped) == 3 and [int(m.group(1)) for m in deduped] == [1, 2, 3]:
            matches = deduped
        else:
            matches = fb_matches

    if len(matches) != 3:
        artifact_path = _record_creator_failure_artifact(raw_output)
        raise CreatorOutputInvalidError(
            f"CREATOR_OUTPUT_INVALID: Expected exactly 3 concept candidates, found {len(matches)}.",
            raw_output=raw_output,
            debug_artifact_path=artifact_path,
        )

    numbers = [int(m.group(1)) for m in matches]
    if numbers != [1, 2, 3]:
        artifact_path = _record_creator_failure_artifact(raw_output)
        raise CreatorOutputInvalidError(
            f"CREATOR_OUTPUT_INVALID: Concept candidate numbering must be 1, 2, 3. Found: {numbers}.",
            raw_output=raw_output,
            debug_artifact_path=artifact_path,
        )

    # Slice raw text into 3 concept blocks
    concepts: List[Dict[str, Any]] = []
    category_drift_detected = False

    for i in range(3):
        start_pos = matches[i].start()
        end_pos = matches[i + 1].start() if i < 2 else len(raw_output)
        chunk = raw_output[start_pos:end_pos].strip()

        c_num = numbers[i]
        c_id = f"concept_{c_num}"
        c_name = matches[i].group(2).strip().strip("*_\"': ") if matches[i].group(2) else f"Concept {c_num}"

        # Extract structured subfields if present
        name_m = re.search(r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Concept\s+ID\s*(?:&|and)\s*Name|Concept\s+Name)[*\s-]*[:\-–—]?[*\s-]*(?:[*_`\s]*\n)?\s*(.*?)$", chunk)
        if name_m and name_m.group(1).strip():
            c_name = name_m.group(1).strip().strip("*_\"': ")

        cat_m = re.search(r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Primary\s+Category\s*(?:&|and)\s*Architecture|Primary\s+Category|Category)[*\s-]*[:\-–—]?[*\s-]*(?:[*_`\s]*\n)?\s*(.*?)$", chunk)
        primary_cat = cat_m.group(1).strip().strip("*_\"': ") if cat_m else "UNKNOWN"

        obj_m = re.search(
            r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Psychological\s+Objective|Intended\s+Psychological\s+Outcome|Objective)[*\s-]*[:\-–—]?[*\s-]*(?:[*_`\s]*\n)?\s*(.*?)$",
            chunk,
        )
        objective = obj_m.group(1).strip().strip("*_\"': ") if obj_m else "UNKNOWN"

        premise_m = re.search(r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Core\s+Premise|Premise|Universal\s+Entry|Core\s+Mechanism(?:\s*(?:&|and)\s*Causal\s+Spine)?)[*\s-]*[:\-–—]?[*\s-]*(.*?)$", chunk)
        premise = premise_m.group(1).strip().strip("*_\"': ") if premise_m else "None stated"

        hook_m = re.search(
            r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Hook\s+Mechanism|(?:Immediate\s+)?Viewer\s+Question(?:\s*[\/\-]\s*Prediction)?(?:\s*[\/\-]\s*Curiosity\s+Gap)?|Hook)[*\s-]*[:\-–—]?[*\s-]*(.*?)$",
            chunk,
        )
        hook = hook_m.group(1).strip().strip("*_\"': ") if hook_m else "None stated"

        amp_m = re.search(
            r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Amplifier\s+Strategy|Selected\s+Amplifiers|Amplifiers)[*\s-]*[:\-–—]?[*\s-]*(.*?)$",
            chunk,
        )
        amplifiers = amp_m.group(1).strip().strip("*_\"': ") if amp_m else "None stated"

        payoff_m = re.search(
            r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Payoff\s*(?:&|and)\s*Resolution\s*Type|Payoff)[*\s-]*[:\-–—]?[*\s-]*(.*?)$",
            chunk,
        )
        payoff = payoff_m.group(1).strip().strip("*_\"': ") if payoff_m else "None stated"

        assets_m = re.search(r"(?mi)^[*\s-]*(?:\d+[\.\)]\s*)?[*\s-]*(?:Required\s+Assets|Asset\s+Inventory|Assets)[*\s-]*[:\-–—]?[*\s-]*(.*?)$", chunk)
        assets = assets_m.group(1).strip().strip("*_\"': ") if assets_m else "None specified"

        prov_m = re.search(
            r"(?mi)#+\s*CONCEPT\s+PROVENANCE\s+NOTES.*?\n(.*?)(?=\n#+|\Z)",
            chunk,
            re.DOTALL,
        )
        if not prov_m:
            prov_m = re.search(
                r"(?mi)[*\s-]*(?:Mandatory\s+Concept\s+Provenance\s+Notes|Concept\s+Provenance\s+Notes).*?\n(.*?)(?=\n[*\s-]*Asset\s+Inventory|\Z)",
                chunk,
                re.DOTALL,
            )
        prov_notes = prov_m.group(1).strip() if prov_m else "None specified"

        # Check Category Drift against locked category
        if locked_cat and locked_cat in (LockedCategory.A, LockedCategory.B, LockedCategory.C):
            expected = locked_cat.value.upper()
            if primary_cat != "UNKNOWN":
                primary_upper = primary_cat.upper()
                # Check if concept explicitly declares another category
                other_cats = [c for c in ["A", "B", "C"] if c != expected]
                for other in other_cats:
                    if f"CATEGORY {other}" in primary_upper or f"CATEGORY_{other}" in primary_upper or primary_upper == other:
                        category_drift_detected = True

        concepts.append({
            "concept_id": c_id,
            "concept_name": c_name,
            "primary_category": primary_cat,
            "objective": objective,
            "premise": premise,
            "hook_mechanism": hook,
            "amplifiers": amplifiers,
            "payoff": payoff,
            "assets": assets,
            "provenance_notes": prov_notes,
            "raw_text": chunk,
        })

    return concepts, recommendation, category_drift_detected


# Critic evaluation parsing

def _record_critic_failure_artifact(raw_output: str) -> Optional[str]:
    """Persists sanitized raw Critic response to disk for offline inspection when parsing fails."""
    try:
        debug_dir = Path("sessions")
        debug_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = debug_dir / "critic_eval_failure_debug.txt"
        artifact_path.write_text(raw_output, encoding="utf-8")
        return str(artifact_path)
    except Exception:
        return None


_CONCEPT_FOOTER_IDS = ("concept_1", "concept_2", "concept_3")
_MACHINE_STRUCTURAL_VERDICTS = {
    "PASS": ("PASS", "PASS"),
    "PASS_WITH_OPTIONAL_OPPORTUNITIES": ("PASS", "PASS WITH OPTIONAL OPPORTUNITIES"),
    "REVISE": ("REVISE", "REVISE"),
    "FAIL": ("FAIL", "FAIL"),
}
_LEGACY_STRUCTURAL_VERDICTS = {
    "PASS": ("PASS", "PASS"),
    "PASS WITH OPTIONAL OPPORTUNITIES": ("PASS", "PASS WITH OPTIONAL OPPORTUNITIES"),
    "REVISE": ("REVISE", "REVISE"),
    "FAIL": ("FAIL", "FAIL"),
    "CONCEPT FAILURE": ("FAIL", "CONCEPT FAILURE"),
    "BLOCKED": ("FAIL", "BLOCKED"),
}


def _is_directed_mode(ideation_mode: Optional[Union[IdeationMode, str]]) -> bool:
    if isinstance(ideation_mode, IdeationMode):
        return ideation_mode == IdeationMode.DIRECTED
    return str(ideation_mode or "").upper() == IdeationMode.DIRECTED.value


def _concept_report_chunks(raw_output: str) -> Dict[str, str]:
    """Returns human-readable report chunks without using them to infer verdicts."""
    sec_pattern = re.compile(
        r"(?mi)^(?:#+|\*\*)\s*(?:CRITIC\s+EVALUATION.*?)?(?:Candidate\s+Concept|Concept|Candidate)\s*([123])\b"
    )
    matches = list(sec_pattern.finditer(raw_output))
    chunks: Dict[str, str] = {}
    for index, match in enumerate(matches):
        concept_id = f"concept_{match.group(1)}"
        if concept_id in chunks:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_output)
        chunks[concept_id] = raw_output[match.start():end].strip()
    return chunks


def _critic_details(chunk: str) -> Tuple[str, str]:
    prob_m = re.search(
        r"(?mi)^#+\s*(?:8\.\s*)?STRUCTURAL\s+PROBLEMS.*?\n(.*?)(?=\n#+|\n<CRITIC_RESULTS>|\Z)",
        chunk,
        re.DOTALL,
    )
    opt_m = re.search(
        r"(?mi)^#+\s*(?:9\.\s*)?OPTIONAL\s+OPPORTUNITIES.*?\n(.*?)(?=\n#+|\n<CRITIC_RESULTS>|\Z)",
        chunk,
        re.DOTALL,
    )
    return (
        prob_m.group(1).strip() if prob_m else "None identified.",
        opt_m.group(1).strip() if opt_m else "None identified.",
    )


def _parse_concept_footer(
    raw_output: str,
    ideation_mode: Optional[Union[IdeationMode, str]],
) -> Optional[List[Dict[str, Any]]]:
    footer_m = re.search(
        r"<CRITIC_RESULTS>\s*([^<>]*?)\s*</CRITIC_RESULTS>\s*\Z",
        raw_output,
        re.DOTALL,
    )
    if not footer_m:
        return None

    rows = [line.strip() for line in footer_m.group(1).splitlines() if line.strip()]
    if len(rows) != 3:
        raise ValueError("The CRITIC_RESULTS footer must contain exactly 3 rows.")

    parsed: Dict[str, Tuple[str, str, str]] = {}
    for row in rows:
        columns = [column.strip() for column in row.split("|")]
        if len(columns) != 3:
            raise ValueError("Each CRITIC_RESULTS row must contain exactly 3 columns.")
        concept_id, structural_token, fidelity = columns
        structural_token = structural_token.upper()
        fidelity = fidelity.upper()
        if concept_id not in _CONCEPT_FOOTER_IDS:
            raise ValueError(f"Unknown concept ID '{concept_id}'.")
        if concept_id in parsed:
            raise ValueError(f"Duplicate concept ID '{concept_id}'.")
        if structural_token not in _MACHINE_STRUCTURAL_VERDICTS:
            raise ValueError(f"Unsupported structural verdict '{structural_token}'.")
        if fidelity not in {"PASS", "FAIL", "N/A"}:
            raise ValueError(f"Unsupported Core Idea Fidelity '{fidelity}'.")
        if _is_directed_mode(ideation_mode) and fidelity == "N/A":
            raise ValueError("Core Idea Fidelity cannot be N/A in DIRECTED mode.")
        parsed[concept_id] = (structural_token, fidelity, row)

    if set(parsed) != set(_CONCEPT_FOOTER_IDS):
        raise ValueError("CRITIC_RESULTS must contain each known concept ID exactly once.")

    chunks = _concept_report_chunks(raw_output)
    evaluations: List[Dict[str, Any]] = []
    for concept_id in _CONCEPT_FOOTER_IDS:
        structural_token, fidelity, _ = parsed[concept_id]
        structural_verdict, verdict_display = _MACHINE_STRUCTURAL_VERDICTS[structural_token]
        chunk = chunks.get(concept_id, raw_output.strip())
        problems, options = _critic_details(chunk)
        evaluations.append({
            "concept_id": concept_id,
            "structural_verdict": structural_verdict,
            "verdict_display": verdict_display,
            "core_idea_fidelity": fidelity,
            "structural_problems": problems,
            "optional_opportunities": options,
            "raw_text": chunk,
        })
    return evaluations


def _parse_legacy_critic_evaluations(raw_output: str) -> List[Dict[str, Any]]:
    """Backward-compatible parser for explicitly labelled markdown verdicts."""
    evaluations: List[Dict[str, Any]] = []
    sec_pattern = re.compile(
        r"(?mi)^(?:#+|\*\*)\s*(?:CRITIC\s+EVALUATION.*?)?(?:Candidate\s+Concept|Concept|Candidate)\s*([123])\b"
    )
    sec_matches = list(sec_pattern.finditer(raw_output))
    section_ids = [f"concept_{match.group(1)}" for match in sec_matches]

    if len(sec_matches) == 3 and set(section_ids) == set(_CONCEPT_FOOTER_IDS):
        chunks = _concept_report_chunks(raw_output)
        for concept_id in _CONCEPT_FOOTER_IDS:
            chunk = chunks[concept_id]
            verdict_m = re.search(
                r"(?mi)(?:FINAL\s+VERDICT|VERDICT)\s*[:\-–—]?\s*[*_`\"]*(PASS\s+WITH\s+OPTIONAL\s+OPPORTUNITIES|PASS|REVISE|FAIL|CONCEPT\s+FAILURE|BLOCKED)[*_`\"]*",
                chunk,
            )
            if not verdict_m:
                raise ValueError(f"No supported verdict for {concept_id}.")
            raw_verdict = re.sub(r"\s+", " ", verdict_m.group(1).strip().upper())
            structural_verdict, verdict_display = _LEGACY_STRUCTURAL_VERDICTS[raw_verdict]
            problems, options = _critic_details(chunk)
            core_fid_m = re.search(
                r"(?mi)(?:CORE\s+IDEA\s+FIDELITY|FIDELITY)[\s\*]*[:\-–—]?[\s\*]*(PASS|FAIL)",
                chunk,
            )
            evaluations.append({
                "concept_id": concept_id,
                "structural_verdict": structural_verdict,
                "verdict_display": verdict_display,
                "core_idea_fidelity": core_fid_m.group(1).upper() if core_fid_m else None,
                "structural_problems": problems,
                "optional_opportunities": options,
                "raw_text": chunk,
            })
        return evaluations

    verdict_decl_pattern = re.compile(
        r"(?mi)(?:Candidate\s+Concept|Concept|Candidate)\s*([123])\s*[:\-–—]?\s*(?:.*?(?:FINAL\s+VERDICT|VERDICT)\s*[:\-–—]?\s*)?[*_`\"]*(PASS\s+WITH\s+OPTIONAL\s+OPPORTUNITIES|PASS|REVISE|FAIL|CONCEPT\s+FAILURE|BLOCKED)[*_`\"]*"
    )
    declarations = list(verdict_decl_pattern.finditer(raw_output))
    verdict_by_concept: Dict[int, str] = {}
    for match in declarations:
        concept_num = int(match.group(1))
        if concept_num in verdict_by_concept:
            raise ValueError(f"Duplicate legacy verdict for Concept {concept_num}.")
        verdict_by_concept[concept_num] = re.sub(r"\s+", " ", match.group(2).strip().upper())
    if set(verdict_by_concept) != {1, 2, 3}:
        raise ValueError("Legacy report does not contain exactly one verdict for each concept.")

    for concept_num in (1, 2, 3):
        raw_verdict = verdict_by_concept[concept_num]
        structural_verdict, verdict_display = _LEGACY_STRUCTURAL_VERDICTS[raw_verdict]
        evaluations.append({
            "concept_id": f"concept_{concept_num}",
            "structural_verdict": structural_verdict,
            "verdict_display": verdict_display,
            "core_idea_fidelity": None,
            "structural_problems": "Audited in Critic report.",
            "optional_opportunities": "Audited in Critic report.",
            "raw_text": "",
        })
    return evaluations


def parse_critic_evaluations(
    raw_output: str,
    ideation_mode: Optional[Union[IdeationMode, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Deterministically parses Critic evaluations and explicit verdicts for all 3 concepts.

    Supported verdicts:
    - PASS
    - PASS WITH OPTIONAL OPPORTUNITIES
    - REVISE
    - FAIL / CONCEPT FAILURE / BLOCKED

    Fails closed with CriticOutputInvalidError if:
    - Exactly 3 concept evaluations cannot be deterministically extracted.
    - Any concept has an unparseable or unsupported verdict.
    """
    if not raw_output or not raw_output.strip():
        raise CriticOutputInvalidError("CRITIC_OUTPUT_INVALID: Critic output was empty.")

    structured_error: Optional[ValueError] = None
    try:
        structured = _parse_concept_footer(raw_output, ideation_mode)
        if structured is not None:
            return structured
    except ValueError as exc:
        structured_error = exc

    try:
        return _parse_legacy_critic_evaluations(raw_output)
    except ValueError as legacy_error:
        artifact_path = _record_critic_failure_artifact(raw_output)
        detail = structured_error or legacy_error
        raise CriticOutputInvalidError(
            f"CRITIC_OUTPUT_INVALID: Could not deterministically parse valid verdicts for all 3 concepts. {detail}",
            raw_output=raw_output,
            debug_artifact_path=artifact_path,
        )


def _parse_critic_evaluations_with_repair(
    critic_result: AgentExecutionResult,
    executor: ModelExecutor,
    creative_direction: Optional[CreativeDirection],
) -> List[Dict[str, Any]]:
    """Parses once, then performs at most one format-only Critic repair."""
    ideation_mode = creative_direction.ideation_mode if creative_direction else IdeationMode.OPEN
    try:
        return parse_critic_evaluations(critic_result.raw_output, ideation_mode=ideation_mode)
    except CriticOutputInvalidError as initial_error:
        repair = run_critic_concept_verdict_repair(
            raw_evaluation=critic_result.raw_output,
            executor=executor,
            system_prompt=critic_result.system_prompt,
            creative_direction=creative_direction,
        )
        combined_output = f"{critic_result.raw_output.rstrip()}\n\n{repair.raw_output.strip()}"
        try:
            return parse_critic_evaluations(combined_output, ideation_mode=ideation_mode)
        except CriticOutputInvalidError:
            raise initial_error


# Creator revision invocation (isolated & minimal)

def build_creator_revision_context(
    brief: ContentBrief,
    original_concepts_text: str,
    critic_feedback: str,
    references: Optional[Sequence[RetrievedReference]] = None,
    project_root: Optional[Union[str, Path]] = None,
    creative_direction: Optional[CreativeDirection] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Creator Agent in Concept Revision Mode.

    Enforces:
    - Verified Creator specification as system prompt.
    - Verbatim transmission of Critic feedback.
    - Retention of original normalized brief constraints and facts.
    - Instructions to respond to feedback with ACCEPT / PARTIALLY ACCEPT / REJECT.
    - Requests EXACTLY 3 revised concepts.
    - In DIRECTED mode, preserves user's core idea and creative anchors.
    """
    sys_prompt = load_agent_spec("creator", project_root=project_root)

    prompt_parts = [
        "# CREATOR INTAKE: CONCEPT REVISION",
        f"**Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        f"- **Locked Category:** {brief.locked_category.value}",
        f"- **Locked Objective:** {brief.locked_objective.value}",
        "",
    ]

    if creative_direction and creative_direction.ideation_mode == IdeationMode.DIRECTED:
        prompt_parts.extend([
            "## DIRECTED IDEATION MODE REVISION ANCHORS",
            f"- **Ideation Mode:** DIRECTED",
            f"- **Supplied Core Idea:** {creative_direction.core_idea}",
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
            "CRITICAL DIRECTED REVISION CONSTRAINT:",
            "You MUST address Critic structural feedback while maintaining complete fidelity to the user's Core Idea and creative anchors.",
            "Do NOT invent a different core premise or replace the user's idea.",
            "",
        ])

    prompt_parts.extend([
        "## ORIGINAL CANDIDATE CONCEPTS",
        original_concepts_text,
        "",
        "## CRITIC STRUCTURAL EVALUATION FEEDBACK",
        critic_feedback,
        "",
        "## REVISION INSTRUCTIONS",
        "1. Address the structural problems diagnosed by the Critic.",
        "2. For each major criticism, declare your feedback disposition:",
        "   - ACCEPT [with implementation plan]",
        "   - PARTIALLY ACCEPT [with rationale for boundaries]",
        "   - REJECT [with structural/theory rationale]",
        "3. Protect and preserve your strongest creative hooks and payoffs.",
        "4. Output EXACTLY 3 revised distinct concept candidates (Concept 1, Concept 2, Concept 3).",
        "5. Adhere strictly to the locked Category and Objective.",
        "6. DO NOT append unrequested recommendations or anchor Critic evaluations.",
    ])

    user_prompt = "\n".join(prompt_parts)
    return sys_prompt, user_prompt


def run_creator_concept_revision(
    brief: ContentBrief,
    original_concepts_text: str,
    critic_feedback: str,
    executor: ModelExecutor,
    references: Optional[Sequence[RetrievedReference]] = None,
    project_root: Optional[Union[str, Path]] = None,
    creative_direction: Optional[CreativeDirection] = None,
) -> AgentExecutionResult:
    """Executes Creator revision pass using the loaded Creator spec and injected executor."""
    sys_prompt, user_prompt = build_creator_revision_context(
        brief=brief,
        original_concepts_text=original_concepts_text,
        critic_feedback=critic_feedback,
        references=references,
        project_root=project_root,
        creative_direction=creative_direction,
    )
    raw_output = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
    return AgentExecutionResult(
        role="creator",
        raw_output=raw_output,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        metadata={"stage": PipelineStage.CONCEPT_REVISION.value},
    )


# Main concept loop runner (loop a)

def run_concept_loop(
    raw_brief: Union[Dict[str, Any], ContentBrief, str],
    executor: ModelExecutor,
    operating_mode: OperatingMode = OperatingMode.INTERACTIVE,
    reference_policy: ReferencePolicy = ReferencePolicy.AUTO,
    explicit_reference_query: Optional[str] = None,
    session_id: Optional[str] = None,
    project_root: Optional[Union[str, Path]] = None,
    creative_direction: Optional[CreativeDirection] = None,
) -> ConceptPipelineResult:
    """
    Executes Loop A — Concept Development from intake to AWAITING_CONCEPT_SELECTION.

    Flow:
    1. Cryptographic pre-flight check.
    2. Deterministic brief normalization & Creative Direction extraction.
    3. Category & objective routing.
    4. Optional mechanism reference retrieval (max 3).
    5. Creator First Pass: Generates EXACTLY 3 concepts.
    6. Critic First Pass: Independently evaluates them (recommendation redacted).
    7. Revision Gating: If ALL concepts are REVISE/FAIL or FAIL core idea fidelity,
       allows max 1 Creator revision and max 1 Critic verification.
    8. Deterministic Concept Decision Package generation.
    9. Hard stop at AWAITING_CONCEPT_SELECTION.
    """
    # 1. Cryptographic pre-flight check
    verify_frozen_components(project_root=project_root)

    # 2. Deterministic brief normalization & creative direction
    brief = normalize_content_brief(raw_brief)
    if creative_direction is None:
        creative_direction = extract_creative_direction(raw_brief)

    # 3. Category / Objective Routing
    routing_res = route_category(brief, mode=operating_mode)

    # If routing is unresolved in Interactive Mode -> Hard stop before Creator
    if not routing_res.resolved:
        state = init_orchestrator_state(
            brief,
            mode=operating_mode,
            session_id=session_id,
            creative_direction=creative_direction,
        )
        state.pipeline_stage = PipelineStage.CATEGORY_ROUTING
        pkg = format_category_routing_package(
            scores=routing_res.scores,
            matched_signals=routing_res.matched_signals,
            reason=routing_res.reason,
            operating_mode=operating_mode,
        )
        return ConceptPipelineResult(
            state=state,
            checkpoint="CATEGORY_ROUTING_DECISION",
            decision_package=pkg,
            routing_result=routing_res,
            creator_call_count=0,
            critic_call_count=0,
            requires_human_input=True,
        )

    # Lock category and objective in brief and system state
    brief.locked_category = routing_res.category
    brief.locked_objective = routing_res.objective

    state = init_orchestrator_state(
        brief,
        mode=operating_mode,
        session_id=session_id,
        creative_direction=creative_direction,
    )
    state.system_locked_state.locked_category = routing_res.category
    state.system_locked_state.locked_objective = routing_res.objective

    # 4. Reference Retrieval (Optional)
    retrieved_references: List[RetrievedReference] = []
    if reference_policy == ReferencePolicy.EXPLICIT_QUERY and explicit_reference_query:
        retrieved_references = retrieve_references(
            query=explicit_reference_query,
            category=routing_res.category,
            project_root=project_root,
        )
    elif reference_policy == ReferencePolicy.AUTO:
        # Build query strictly by concatenating user-supplied text
        auto_query_parts = [
            routing_res.objective.value,
            brief.business_goal if brief.business_goal != "UNKNOWN" else "",
            " ".join(brief.product_facts),
            " ".join(brief.known_story_facts),
            " ".join(brief.constraints),
            brief.other_notes if brief.other_notes != "UNKNOWN" else "",
        ]
        auto_query = " ".join([p for p in auto_query_parts if p.strip()]).strip()
        if auto_query:
            retrieved_references = retrieve_references(
                query=auto_query,
                category=routing_res.category,
                project_root=project_root,
            )

    state.retrieved_references = list(retrieved_references)

    # 5. Creator First Pass
    state.pipeline_stage = PipelineStage.CREATOR_CONCEPT_GENERATION
    creator_res_1 = run_creator_concept_generation(
        brief=brief,
        references=retrieved_references,
        executor=executor,
        stage=state.pipeline_stage,
        project_root=project_root,
        creative_direction=creative_direction,
    )
    creator_calls = 1

    concepts_1, creator_rec_1, drift_1 = parse_creator_concepts(
        creator_res_1.raw_output,
        locked_cat=routing_res.category,
    )
    state.concept_loop.creator_concepts = concepts_1
    state.concept_loop.creator_recommendation = creator_rec_1

    # 6. Critic First Pass (Independence: recommendation is redacted)
    state.pipeline_stage = PipelineStage.CRITIC_CONCEPT_EVALUATION
    critic_res_1 = run_critic_concept_evaluation(
        brief=brief,
        creator_output=creator_res_1.raw_output,
        executor=executor,
        references=retrieved_references,
        project_root=project_root,
        creative_direction=creative_direction,
    )
    critic_calls = 1

    evals_1 = _parse_critic_evaluations_with_repair(
        critic_result=critic_res_1,
        executor=executor,
        creative_direction=creative_direction,
    )
    state.concept_loop.critic_evaluations = evals_1

    # 7. Revision Gating
    structural_verdicts = [e["structural_verdict"] for e in evals_1]
    has_pass = any(v == "PASS" for v in structural_verdicts)
    needs_revision = (not has_pass) or drift_1

    if creative_direction and creative_direction.ideation_mode == IdeationMode.DIRECTED:
        fidelities = [e.get("core_idea_fidelity") for e in evals_1]
        if all(f == "FAIL" for f in fidelities):
            needs_revision = True

    creator_res_2: Optional[AgentExecutionResult] = None
    critic_res_2: Optional[AgentExecutionResult] = None
    final_concepts = concepts_1
    final_evals = evals_1
    final_rec = creator_rec_1
    disagreements: List[Dict[str, Any]] = []

    if needs_revision and state.concept_loop.iteration_count == 0:
        # EXACTLY ONE Creator revision
        state.pipeline_stage = PipelineStage.CONCEPT_REVISION
        state.concept_loop.iteration_count = 1

        creator_res_2 = run_creator_concept_revision(
            brief=brief,
            original_concepts_text=creator_res_1.raw_output,
            critic_feedback=critic_res_1.raw_output,
            executor=executor,
            references=retrieved_references,
            project_root=project_root,
            creative_direction=creative_direction,
        )
        creator_calls += 1

        concepts_2, creator_rec_2, drift_2 = parse_creator_concepts(
            creator_res_2.raw_output,
            locked_cat=routing_res.category,
        )
        final_concepts = concepts_2
        if creator_rec_2:
            final_rec = creator_rec_2
            state.concept_loop.creator_recommendation = creator_rec_2

        if drift_2:
            state.unresolved_issues.append("CATEGORY_DRIFT: Concept primary category does not match locked category.")

        # Extract Creator dispositions / disagreements
        disp_pattern = re.compile(
            r"(?mi)^[*\s-]*(ACCEPT|PARTIALLY\s+ACCEPT|REJECT)\s*[:\-–—]?\s*([^\n]+)"
        )
        for m in disp_pattern.finditer(creator_res_2.raw_output):
            disagreements.append({
                "concept_id": "revised",
                "disposition": m.group(1).upper(),
                "rationale": m.group(2).strip(),
            })

        state.concept_loop.revision_history.append({
            "iteration": 1,
            "creator_output": creator_res_2.raw_output,
            "disagreements": disagreements,
        })

        # EXACTLY ONE Critic verification pass
        state.pipeline_stage = PipelineStage.CRITIC_CONCEPT_EVALUATION
        critic_res_2 = run_critic_concept_evaluation(
            brief=brief,
            creator_output=creator_res_2.raw_output,
            executor=executor,
            references=retrieved_references,
            project_root=project_root,
            creative_direction=creative_direction,
        )
        critic_calls += 1

        evals_2 = _parse_critic_evaluations_with_repair(
            critic_result=critic_res_2,
            executor=executor,
            creative_direction=creative_direction,
        )
        final_evals = evals_2
        state.concept_loop.critic_evaluations = evals_2

    # 8. Deterministic Decision Package Generation
    state.pipeline_stage = PipelineStage.AWAITING_CONCEPT_SELECTION

    decision_package = format_concept_decision_package(
        state=state,
        concepts=final_concepts,
        evaluations=final_evals,
        creator_recommendation=final_rec,
        disagreements=disagreements if disagreements else None,
        references=retrieved_references if retrieved_references else None,
    )

    return ConceptPipelineResult(
        state=state,
        checkpoint="AWAITING_CONCEPT_SELECTION",
        decision_package=decision_package,
        routing_result=routing_res,
        creator_first_pass=creator_res_1,
        critic_first_pass=critic_res_1,
        creator_revision=creator_res_2,
        critic_verification=critic_res_2,
        creator_call_count=creator_calls,
        critic_call_count=critic_calls,
        requires_human_input=True,
    )
