"""
Agent Execution Harness layer for Short-Form Content Orchestrator V1.

Coordinates deterministic execution and context preparation for Creator Agent V1.8
and Critic Agent V1.5 under strict integrity, provenance, and independence controls.

Guarantees:
- Provider-agnostic ModelExecutor abstraction and deterministic FakeModelExecutor.
- Startup integrity-gated agent specification loading from disk.
- Creator and Critic specification isolation.
- Maximum 3 references; mechanism-only transfer (no transcripts, anchors, or summaries).
- Fact / Provenance sections and Asset sections kept strictly separate.
- Deterministic Creator recommendation redaction before Critic intake.
- Fails closed with RECOMMENDATION_REDACTION_FAILED if recommendation cannot be stripped.
- Raw Creator output preservation in execution results.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from orchestrator.integrity import (
    IntegrityViolationError,
    get_default_project_root,
    verify_frozen_components,
)
from orchestrator.models import (
    ContentBrief,
    CreativeDirection,
    IdeationMode,
    OperatingMode,
    PipelineStage,
    RetrievedReference,
    SelectedConceptState,
)

# Maximum references allowed to pass to an agent
MAX_AGENT_REFERENCES: int = 3

# Specific trigger strings for recommendation anchoring detection
RECOMMENDATION_TRIGGERS: Sequence[str] = (
    "CREATOR RECOMMENDATION",
    "RECOMMENDED DIRECTION",
    "Recommended Concept:",
    "## Recommendation",
    "# Recommended Direction",
)


# Exceptions

class RecommendationRedactionError(Exception):
    """Raised when Creator's recommendation cannot be deterministically redacted."""
    pass


# Model executor abstractions

class ModelExecutor(ABC):
    """Abstract interface for model execution (LLM completions)."""

    @abstractmethod
    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Executes a prompt against a language model provider.
        Returns the raw completion string.
        """
        pass


class FakeModelExecutor(ModelExecutor):
    """
    Deterministic in-memory executor for offline testing and verification.
    Records all calls in call_history.
    """

    def __init__(
        self,
        default_response: str = "",
        responses: Optional[Dict[str, str]] = None,
        handler: Optional[Callable[[str, Optional[str]], str]] = None,
    ) -> None:
        self.default_response = default_response
        self.responses = responses or {}
        self.handler = handler
        self.call_history: List[Dict[str, Optional[str]]] = []

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        self.call_history.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.handler is not None:
            return self.handler(prompt, system_prompt)
        for substring_key, canned_response in self.responses.items():
            if substring_key in prompt:
                return canned_response
        return self.default_response


@dataclass
class AgentExecutionResult:
    """Stores the execution output and prompts of an agent invocation."""
    role: str
    raw_output: str
    system_prompt: str
    user_prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# Integrity-gated agent specification loading

def load_agent_spec(role: str, project_root: Optional[Union[str, Path]] = None) -> str:
    """
    Loads and returns the authoritative specification text for Creator or Critic.

    Execution Flow:
    1. Resolves project root.
    2. Runs verify_frozen_components(root) FIRST.
       Fails closed by letting IntegrityViolationError propagate if tampered.
    3. Reads the corresponding authoritative file.
    4. Enforces role isolation (Creator spec never contains Critic evaluator, and vice versa).
    """
    root = Path(project_root) if project_root else get_default_project_root()

    # 1. Cryptographic and semantic integrity gate
    verify_frozen_components(project_root=root)

    role_clean = role.strip().lower()
    if role_clean == "creator":
        spec_path = root / "creator_agent_v1.md"
        if not spec_path.is_file():
            raise FileNotFoundError(f"Creator agent specification not found: {spec_path}")
        spec_text = spec_path.read_text(encoding="utf-8")
        return spec_text

    elif role_clean == "critic":
        spec_path = root / "critic_agent_v1_4.md"
        if not spec_path.is_file():
            raise FileNotFoundError(f"Critic agent specification not found: {spec_path}")
        spec_text = spec_path.read_text(encoding="utf-8")
        return spec_text

    else:
        raise ValueError(f"Unknown agent role '{role}'. Expected 'creator' or 'critic'.")


# Recommendation redaction (critic independence)

def redact_creator_recommendation(creator_output: str) -> str:
    """
    Deterministically strips recommendation metadata and sections from Creator output
    before sending candidate concepts to Critic for evaluation.

    Triggers:
    - CREATOR RECOMMENDATION
    - RECOMMENDED DIRECTION
    - Recommended Concept:
    - ## Recommendation
    - # Recommended Direction

    Fails closed with RecommendationRedactionError("RECOMMENDATION_REDACTION_FAILED: ...")
    if any recommendation trigger remains detected after redaction.
    """
    if not creator_output:
        return ""

    upper_text = creator_output.upper()
    has_trigger = any(t.upper() in upper_text for t in RECOMMENDATION_TRIGGERS)
    if not has_trigger:
        return creator_output

    text = creator_output

    # 1. Section-level redaction: remove markdown headings matching Recommendation/Recommended Direction
    # and all their contents up to the next heading of any level (# or ##) or end of string.
    section_pattern = re.compile(
        r'(?mi)^#+\s*(?:Creator\s+)?Recommend(?:ation|ed\s+Direction).*?(?=\n#+\s+[^\n]+|\Z)',
        re.DOTALL
    )
    text = section_pattern.sub('', text)

    # 2. Line-level redaction: remove inline recommendation lines
    inline_pattern = re.compile(
        r'(?mi)^[*\s-]*\**\s*(?:CREATOR\s+RECOMMENDATION|RECOMMENDED\s+DIRECTION|Recommended\s+Concept)\s*\**\s*:?.*$',
    )
    text = inline_pattern.sub('', text)

    # 3. Clean up excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text).strip()

    # 4. Post-redaction safety check: FAIL CLOSED if any trigger remains
    post_upper = text.upper()
    for trigger in RECOMMENDATION_TRIGGERS:
        if trigger.upper() in post_upper:
            raise RecommendationRedactionError(
                f"RECOMMENDATION_REDACTION_FAILED: Trigger '{trigger}' was detected and could not be safely removed."
            )

    if not text.strip():
        raise RecommendationRedactionError(
            "RECOMMENDATION_REDACTION_FAILED: Creator output became completely empty after recommendation redaction."
        )

    return text


# Reference mechanism formatting

def format_reference_mechanisms(references: Optional[Sequence[RetrievedReference]]) -> str:
    """
    Formats up to 3 retrieved references for injection into Creator or Critic contexts.

    Contract:
    - Maximum 3 references.
    - Mechanism-only: outputs canonical structural and evaluative guidance, never source surfaces.
    - NEVER includes raw video transcripts, transcript anchors, or literal source summaries.
    """
    if not references:
        return ""

    if len(references) > MAX_AGENT_REFERENCES:
        raise ValueError(
            f"Maximum {MAX_AGENT_REFERENCES} references allowed in agent context, got: {len(references)}"
        )

    lines: List[str] = [
        "## REFERENCE MECHANISMS (STRUCTURAL INSPIRATION ONLY)",
        "The following verified reference mechanisms are provided strictly for structural mechanism adaptation.",
        "CRITICAL RULE: Adapt ONLY the abstract mechanism to the current brief.",
        "NEVER copy any forbidden surface elements!",
        "",
    ]

    for ref in references:
        lines.append(f"### Reference Mechanism: {ref.reference_id}")
        lines.append(f"- **Abstract Mechanism:**\n  {ref.authoritative_abstract_mechanism}")
        if ref.structural_architecture:
            lines.append(f"- **Structural Architecture:**\n  {ref.structural_architecture}")
        if ref.why_this_works:
            lines.append(f"- **Why This Works:**\n  {ref.why_this_works}")
        if ref.strongest_elements:
            lines.append("- **Strongest Elements:**")
            for elem in ref.strongest_elements:
                lines.append(f"  - {elem}")
        if ref.critic_use:
            lines.append(f"- **Critic Use:**\n  {ref.critic_use}")
        lines.append("- **Forbidden Surface Elements (DO NOT COPY):**")
        for elem in ref.forbidden_surface_elements:
            lines.append(f"  - {elem}")
        lines.append("")

    return "\n".join(lines).strip()


# Context builders

def build_creator_concept_context(
    brief: ContentBrief,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    stage: PipelineStage = PipelineStage.CREATOR_CONCEPT_GENERATION,
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Creator Agent in Concept Generation Mode.

    Enforces:
    - Verified Creator specification as system prompt.
    - Strict separation of Verified Facts vs Production Assets.
    - Mechanism-only references (max 3).
    - Preserved brief constraints.
    - Respects IdeationMode: DIRECTED (locks core idea and anchors) vs OPEN (invents concepts).
    """
    system_prompt = load_agent_spec("creator", project_root=project_root)
    direction = creative_direction or CreativeDirection()

    prod_facts_text = "\n".join([f"  - {f}" for f in brief.product_facts]) if brief.product_facts else "  - None provided"
    story_facts_text = "\n".join([f"  - {f}" for f in brief.known_story_facts]) if brief.known_story_facts else "  - None provided"
    avail_assets_text = "\n".join([f"  - {a}" for f in brief.available_assets for a in [f]]) if brief.available_assets else "  - None provided"
    unknown_assets_text = "\n".join([f"  - {a}" for f in brief.unknown_assets for a in [f]]) if brief.unknown_assets else "  - None provided"
    constraints_text = "\n".join([f"  - {c}" for c in brief.constraints]) if brief.constraints else "  - None provided"
    limitations_text = "\n".join([f"  - {p}" for p in brief.production_limitations]) if brief.production_limitations else "  - None provided"
    user_refs_text = "\n".join([f"  - {r}" for r in brief.user_references]) if brief.user_references else "  - None provided"

    ref_block = format_reference_mechanisms(references) if references else ""

    prompt_parts = [
        "# CREATOR INTAKE: CONCEPT GENERATION",
        f"**Pipeline Stage:** {stage.value}",
        "",
        "## CONTENT BRIEF PARAMETERS",
        f"- **Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        f"- **Business Goal:** {brief.business_goal}",
        f"- **Requested Category:** {brief.requested_category.value}",
        f"- **Locked Category:** {brief.locked_category.value}",
        f"- **Locked Objective:** {brief.locked_objective.value}",
        f"- **Target Audience:** {brief.audience}",
        f"- **Target Platform:** {brief.platform}",
        f"- **Desired Length:** {brief.desired_length}",
        f"- **Tone:** {brief.tone}",
        f"- **Creative Freedom:** {brief.creative_freedom.value}",
        f"- **Call to Action (CTA):** {brief.cta}",
        f"- **Language:** {brief.language}",
        f"- **Other Notes:** {brief.other_notes}",
        "",
        "## VERIFIED PRODUCT & KNOWN STORY FACTS",
        "The following facts are verified and grounded in reality:",
        "- **Product Facts:**",
        prod_facts_text,
        "- **Known Story Facts:**",
        story_facts_text,
        "",
        "## PRODUCTION ASSET INVENTORY",
        "Physical footage and media availability:",
        "- **Available Assets (Confirmed to Exist):**",
        avail_assets_text,
        "- **Unknown Assets (To Be Audited / Filmed):**",
        unknown_assets_text,
        "",
        "## CONSTRAINTS & LIMITATIONS",
        "- **Constraints:**",
        constraints_text,
        "- **Production Limitations:**",
        limitations_text,
        "- **User Reference Links:**",
        user_refs_text,
    ]

    if direction.ideation_mode == IdeationMode.DIRECTED:
        dir_parts = [
            "",
            "## DIRECTED IDEATION MODE",
            "The user's CORE IDEA is system-locked for this concept-generation run.",
            "",
            "Do NOT replace the premise.",
            "Do NOT generate unrelated ideas.",
            "",
            "Generate EXACTLY 3 distinct EXECUTIONS of the same core idea.",
            "",
            "Variation should come from:",
            "- hook execution;",
            "- framing;",
            "- progression;",
            "- structural device;",
            "- amplifier selection;",
            "- visual mechanism;",
            "- payoff execution;",
            "",
            "not from replacing the central idea.",
            "",
            f"- **CORE IDEA:** {direction.core_idea}",
        ]
        if direction.must_preserve:
            dir_parts.append("- **MUST PRESERVE (Creative Locks):**")
            for mp in direction.must_preserve:
                dir_parts.append(f"  - {mp}")
        if direction.desired_hook:
            dir_parts.append(f"- **DESIRED HOOK:** {direction.desired_hook}")
        if direction.desired_ending:
            dir_parts.append(f"- **DESIRED ENDING:** {direction.desired_ending}")
        if direction.must_avoid:
            dir_parts.append("- **MUST AVOID (Additional Constraints):**")
            for ma in direction.must_avoid:
                dir_parts.append(f"  - {ma}")
        prompt_parts.extend(dir_parts)
    else:
        prompt_parts.extend([
            "",
            "## OPEN IDEATION MODE",
            "Creator Role: Invent concepts.",
            "The user wants the Creator to invent content concepts.",
            "Generate EXACTLY 3 genuinely distinct concepts adhering strictly to Script Theory.",
            "Creator may invent the central creative premise within existing truth/provenance rules.",
        ])

    if ref_block:
        prompt_parts.extend(["", ref_block])

    prompt_parts.extend([
        "",
        "## TASK INSTRUCTIONS",
    ])

    if direction.ideation_mode == IdeationMode.DIRECTED:
        prompt_parts.extend([
            "1. Generate EXACTLY 3 distinct EXECUTIONS of the user's locked core idea (do not replace the premise).",
            "2. For each execution direction, specify:",
            "   - Concept ID (e.g. Concept 1, Concept 2, Concept 3)",
            "   - Concept Name",
            "   - Primary Category (Category A, B, or C)",
            "   - Psychological Objective (Attention, Attachment, or Trust)",
            "   - Core Premise & Familiarity/Relevance Job",
            "   - Hook Mechanism",
            "   - Progression (Step-by-step)",
            "   - Selected Amplifiers",
            "   - Meaningful Payoff",
            "   - Brand / Product Integration",
            "   - Provenance Inventory (classify claims as REAL_SUPPLIED, CREATIVE_PLACEHOLDER, etc.)",
            "   - Asset Inventory (classify assets as ASSET_CONFIRMED, NEEDS_CREATION, etc.)",
            "3. If adapting any reference mechanism, adhere strictly to the mechanism and DO NOT copy forbidden surface elements. In DIRECTED Mode, reference mechanisms may ONLY influence execution mechanisms and must NEVER override or replace the locked core idea, must_preserve anchors, desired hook, or desired ending. Precedence order: Supplied Core Idea > Category Objective > Reference Mechanism.",
            "4. DO NOT append unrequested final recommendations or anchor Critic evaluations.",
        ])
    else:
        prompt_parts.extend([
            "1. Generate EXACTLY 3 distinct concept candidates adhering strictly to Script Theory. Creator may invent the central creative premise within existing truth/provenance rules.",
            "2. For each concept, specify:",
            "   - Concept ID (e.g. Concept 1, Concept 2, Concept 3)",
            "   - Concept Name",
            "   - Primary Category (Category A, B, or C)",
            "   - Psychological Objective (Attention, Attachment, or Trust)",
            "   - Core Premise & Familiarity/Relevance Job",
            "   - Hook Mechanism",
            "   - Progression (Step-by-step)",
            "   - Selected Amplifiers",
            "   - Meaningful Payoff",
            "   - Brand / Product Integration",
            "   - Provenance Inventory (classify claims as REAL_SUPPLIED, CREATIVE_PLACEHOLDER, etc.)",
            "   - Asset Inventory (classify assets as ASSET_CONFIRMED, NEEDS_CREATION, etc.)",
            "3. If adapting any reference mechanism, adhere strictly to the mechanism and DO NOT copy forbidden surface elements.",
            "4. DO NOT append unrequested final recommendations or anchor Critic evaluations.",
        ])

    user_prompt = "\n".join(prompt_parts)
    return system_prompt, user_prompt


def build_critic_concept_context(
    brief: ContentBrief,
    creator_output: str,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Critic Agent in Concept Evaluation Mode.

    Enforces:
    - Verified Critic specification as system prompt.
    - Full original normalized ContentBrief preserved without lossy or creative intermediary rewrites.
    - Strict separation of Fact/Provenance sections and Production Asset sections.
    - Deterministic redaction of Creator recommendations to prevent evaluation anchoring.
    - Mechanism-only references (max 3).
    - If IdeationMode is DIRECTED: audits Core Idea Fidelity for each candidate concept.
    """
    system_prompt = load_agent_spec("critic", project_root=project_root)
    direction = creative_direction or CreativeDirection()

    # Deterministic recommendation redaction (Fails closed on anchoring triggers)
    sanitized_output = redact_creator_recommendation(creator_output)

    ref_block = format_reference_mechanisms(references) if references else ""

    prod_facts_text = "\n".join([f"  - {f}" for f in brief.product_facts]) if brief.product_facts else "  - None provided"
    story_facts_text = "\n".join([f"  - {f}" for f in brief.known_story_facts]) if brief.known_story_facts else "  - None provided"
    avail_assets_text = "\n".join([f"  - {a}" for a in brief.available_assets]) if brief.available_assets else "  - None provided"
    unknown_assets_text = "\n".join([f"  - {a}" for a in brief.unknown_assets]) if brief.unknown_assets else "  - None provided"
    constraints_text = "\n".join([f"  - {c}" for c in brief.constraints]) if brief.constraints else "  - None provided"
    limitations_text = "\n".join([f"  - {p}" for p in brief.production_limitations]) if brief.production_limitations else "  - None provided"
    user_refs_text = "\n".join([f"  - {r}" for r in brief.user_references]) if brief.user_references else "  - None provided"

    prompt_parts = [
        "# CRITIC INTAKE: CONCEPT EVALUATION",
        "## ORIGINAL NORMALIZED CONTENT BRIEF",
        f"- **Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        f"- **Business Goal:** {brief.business_goal}",
        f"- **Requested Category:** {brief.requested_category.value}",
        f"- **Locked Category:** {brief.locked_category.value}",
        f"- **Locked Objective:** {brief.locked_objective.value}",
        f"- **Target Audience:** {brief.audience}",
        f"- **Target Platform:** {brief.platform}",
        f"- **Desired Length:** {brief.desired_length}",
        f"- **Tone:** {brief.tone}",
        f"- **Creative Freedom:** {brief.creative_freedom.value}",
        f"- **Call to Action (CTA):** {brief.cta}",
        f"- **Language:** {brief.language}",
        f"- **Other Notes:** {brief.other_notes}",
        "",
        "## VERIFIED PRODUCT & KNOWN STORY FACTS",
        "The following factual claims were supplied in the intake brief:",
        "- **Product Facts:**",
        prod_facts_text,
        "- **Known Story Facts:**",
        story_facts_text,
        "",
        "## PRODUCTION ASSET INVENTORY",
        "Physical asset availability from intake brief:",
        "- **Available Assets (Confirmed):**",
        avail_assets_text,
        "- **Unknown Assets (To Be Audited / Created):**",
        unknown_assets_text,
        "",
        "## CONSTRAINTS & LIMITATIONS",
        "- **Constraints:**",
        constraints_text,
        "- **Production Limitations:**",
        limitations_text,
        "- **User Reference Links:**",
        user_refs_text,
    ]

    if direction.ideation_mode == IdeationMode.DIRECTED:
        dir_parts = [
            "",
            "## DIRECTED IDEATION MODE AUDIT",
            "The user supplied a locked CORE IDEA and creative anchors:",
            f"- **CORE IDEA:** {direction.core_idea}",
        ]
        if direction.must_preserve:
            dir_parts.append("- **MUST PRESERVE:**")
            for mp in direction.must_preserve:
                dir_parts.append(f"  - {mp}")
        if direction.desired_hook:
            dir_parts.append(f"- **DESIRED HOOK:** {direction.desired_hook}")
        if direction.desired_ending:
            dir_parts.append(f"- **DESIRED ENDING:** {direction.desired_ending}")
        if direction.must_avoid:
            dir_parts.append("- **MUST AVOID:**")
            for ma in direction.must_avoid:
                dir_parts.append(f"  - {ma}")
        prompt_parts.extend(dir_parts)

    if ref_block:
        prompt_parts.extend(["", ref_block])

    prompt_parts.extend([
        "",
        "## CANDIDATE CONCEPTS TO EVALUATE",
        "Evaluate the following candidate concepts independently according to Critic Agent V1.5 rubrics:",
        "",
        sanitized_output,
        "",
        "## EVALUATION INSTRUCTIONS",
        "1. Perform an independent, unanchored evaluation of each candidate concept.",
        "2. Audit Category Architecture match and psychological job fidelity.",
        "3. Audit mechanism-vs-surface copying if reference mechanisms are present.",
        "4. Audit epistemic provenance (grounded facts vs unverified placeholders).",
        "5. Audit asset feasibility (available assets vs creation burden).",
        "6. Output structured scores and clear diagnostic feedback for the human decision-maker.",
    ])

    if direction.ideation_mode == IdeationMode.DIRECTED:
        prompt_parts.extend([
            "7. AUDIT CORE IDEA FIDELITY:",
            "   For EACH candidate concept, explicitly audit CORE IDEA FIDELITY:",
            "   - Output exactly: 'CORE IDEA FIDELITY: PASS' or 'CORE IDEA FIDELITY: FAIL'",
            "   - Check whether core_idea remains central.",
            "   - Check whether must_preserve items remain intact.",
            "   - Check whether desired_hook is preserved when supplied.",
            "   - Check whether desired_ending is preserved when supplied.",
            "   - Check whether must_avoid constraints are respected.",
            "   - If a concept replaces or materially abandons the supplied directed idea, output 'CORE IDEA FIDELITY: FAIL' and assign a structural verdict of REVISE or FAIL.",
        ])

    fidelity_value = "PASS or FAIL" if direction.ideation_mode == IdeationMode.DIRECTED else "PASS, FAIL, or N/A"
    prompt_parts.extend([
        "",
        "## REQUIRED MACHINE-READABLE VERDICT FOOTER",
        "Keep the complete human-readable evaluation above, then end the response with exactly this footer format:",
        "<CRITIC_RESULTS>",
        "concept_1|PASS|PASS",
        "concept_2|REVISE|FAIL",
        "concept_3|PASS|PASS",
        "</CRITIC_RESULTS>",
        "Use exactly one row for each known ID: concept_1, concept_2, concept_3.",
        "Structural verdict must be PASS, PASS_WITH_OPTIONAL_OPPORTUNITIES, REVISE, or FAIL.",
        f"Core Idea Fidelity must be {fidelity_value}.",
        "Do not add any text after </CRITIC_RESULTS>.",
    ])

    user_prompt = "\n".join(prompt_parts)
    return system_prompt, user_prompt


def build_creator_script_context(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Creator Agent in Script Mode.

    Enforces:
    - Verified Creator specification as system prompt.
    - Locked selected concept foundation.
    - Separation of Provenance items vs Asset items.
    - Preserves and transmits directed creative anchors if in DIRECTED mode.
    """
    system_prompt = load_agent_spec("creator", project_root=project_root)
    direction = creative_direction or CreativeDirection()

    ref_block = format_reference_mechanisms(references) if references else ""

    provenance_text = "\n".join([f"  - [{p.fact_status.value}] {p.claim}" for p in selected_concept.provenance]) if selected_concept.provenance else "  - None specified"
    assets_text = "\n".join([f"  - [{a.asset_status.value}] {a.asset_name}" for a in selected_concept.assets]) if selected_concept.assets else "  - None specified"
    placeholders_text = "\n".join([f"  - {p}" for p in selected_concept.placeholders]) if selected_concept.placeholders else "  - None specified"

    prompt_parts = [
        "# CREATOR INTAKE: SCRIPT GENERATION",
        f"**Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        f"- **Language:** {brief.language}",
        "",
        "## LOCKED SELECTED CONCEPT FOUNDATION",
        f"- **Concept ID:** {selected_concept.concept_id}",
        f"- **Concept Name:** {selected_concept.concept_name}",
        f"- **Primary Category:** {selected_concept.primary_category.value}",
        f"- **Psychological Objective:** {selected_concept.objective.value}",
        f"- **Core Premise:** {selected_concept.premise}",
        f"- **Hook Mechanism:** {selected_concept.hook_mechanism}",
        f"- **Progression:** {'; '.join(selected_concept.progression)}",
        f"- **Selected Amplifiers:** {', '.join(selected_concept.selected_amplifiers)}",
        f"- **Payoff:** {selected_concept.payoff}",
        f"- **Brand / Product Integration:** {selected_concept.brand_product_integration}",
        "",
        "## PROVENANCE & FACT STATUS",
        provenance_text,
        "",
        "## PRODUCTION ASSET STATUS",
        assets_text,
        "",
        "## UNRESOLVED PLACEHOLDERS",
        placeholders_text,
    ]

    if direction.ideation_mode == IdeationMode.DIRECTED:
        dir_parts = [
            "",
            "## DIRECTED CREATIVE ANCHORS (SYSTEM-LOCKED)",
            "- **Ideation Mode:** DIRECTED",
            f"- **Core Idea:** {direction.core_idea}",
        ]
        if direction.must_preserve:
            dir_parts.append("- **Must Preserve:**")
            for mp in direction.must_preserve:
                dir_parts.append(f"  - {mp}")
        if direction.desired_hook:
            dir_parts.append(f"- **Desired Hook:** {direction.desired_hook}")
        if direction.desired_ending:
            dir_parts.append(f"- **Desired Ending:** {direction.desired_ending}")
        if direction.must_avoid:
            dir_parts.append("- **Must Avoid:**")
            for ma in direction.must_avoid:
                dir_parts.append(f"  - {ma}")
        dir_parts.extend([
            "",
            "The full script may EXPAND these anchors. It may NOT silently replace them.",
        ])
        prompt_parts.extend(dir_parts)

    if ref_block:
        prompt_parts.extend(["", ref_block])

    prompt_parts.extend([
        "",
        "## SCRIPT TASK INSTRUCTIONS",
        "1. Write a complete, production-ready short-form video script executing the locked concept.",
        "2. Detail visual action beats, audio/spoken dialogue, on-screen text, and timing in seconds.",
        "3. Preserve all verified facts exactly; do not invent unverified claims as factual truth.",
        "4. If unresolved placeholders remain, indicate Direction Script requirements clearly.",
    ])

    user_prompt = "\n".join(prompt_parts)
    return system_prompt, user_prompt


def build_critic_script_context(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    candidate_script: str,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[str, str]:
    """
    Builds (system_prompt, user_prompt) for Critic Agent in Script Evaluation Mode.

    Enforces:
    - Verified Critic specification as system prompt.
    - Independent audit of candidate script against locked concept and brief facts.
    - Strict separation of Fact/Provenance audit and Production Asset audit.
    - If IdeationMode is DIRECTED: audits Core Idea Fidelity for the script.
    """
    system_prompt = load_agent_spec("critic", project_root=project_root)
    direction = creative_direction or CreativeDirection()

    ref_block = format_reference_mechanisms(references) if references else ""

    prompt_parts = [
        "# CRITIC INTAKE: SCRIPT EVALUATION",
        f"- **Brand:** {brief.brand}",
        f"- **Product:** {brief.product}",
        "",
        "## LOCKED CONCEPT FOUNDATION",
        f"- **Concept ID:** {selected_concept.concept_id}",
        f"- **Concept Name:** {selected_concept.concept_name}",
        f"- **Category:** {selected_concept.primary_category.value}",
        f"- **Objective:** {selected_concept.objective.value}",
        f"- **Hook:** {selected_concept.hook_mechanism}",
        f"- **Payoff:** {selected_concept.payoff}",
        "",
        "## CANDIDATE SCRIPT TO EVALUATE",
        candidate_script,
        "",
        "## EVALUATION ROLE",
        "Your primary role is to diagnose creative effectiveness, not to rewrite the script.",
        "Evaluate the script against its category goal, psychological objective, Universal Entry, hook/prediction, structure, active amplifiers, visual storytelling, information progression, payoff, originality, and the retrieved reference guidance.",
        "Keep technical and production integrity separate from creative effectiveness.",
        "Do not provide replacement copy or a rewritten script.",
        "",
        "## REQUIRED HUMAN-READABLE EVALUATION",
        "Use these exact headings before the machine footer:",
        "1. CREATIVE EFFECTIVENESS: X.X/10",
        "2. TECHNICAL / PRODUCTION INTEGRITY: X.X/10",
        "3. STRONGEST PARTS",
        "4. CREATIVE PROBLEMS AND VIEWER PSYCHOLOGY",
        "5. REVISION DIRECTION (diagnosis and goals only; do not rewrite)",
        "6. TECHNICAL / PRODUCTION ISSUES",
        "7. REFERENCE EXECUTION",
        "8. STRUCTURAL VERDICT",
        "State Core Idea Fidelity explicitly where applicable.",
        "Audit fact preservation and production feasibility, but do not let those technical checks replace the creative diagnosis.",
    ]

    if direction.ideation_mode == IdeationMode.DIRECTED:
        dir_parts = [
            "",
            "## DIRECTED CREATIVE ANCHORS AUDIT",
            "- **Ideation Mode:** DIRECTED",
            f"- **Core Idea:** {direction.core_idea}",
        ]
        if direction.must_preserve:
            dir_parts.append("- **Must Preserve:**")
            for mp in direction.must_preserve:
                dir_parts.append(f"  - {mp}")
        if direction.desired_hook:
            dir_parts.append(f"- **Desired Hook:** {direction.desired_hook}")
        if direction.desired_ending:
            dir_parts.append(f"- **Desired Ending:** {direction.desired_ending}")
        if direction.must_avoid:
            dir_parts.append("- **Must Avoid:**")
            for ma in direction.must_avoid:
                dir_parts.append(f"  - {ma}")
        prompt_parts.extend(dir_parts)
        prompt_parts.extend([
            "",
            "AUDIT CORE IDEA FIDELITY:",
            "   Explicitly output 'CORE IDEA FIDELITY: PASS' or 'CORE IDEA FIDELITY: FAIL'.",
            "   Verify whether the script faithfully executes the user's locked core idea and creative anchors without abandoning or replacing them.",
            "   If the script abandons or replaces the locked core idea, assign structural verdict REVISE or FAIL (cannot reach READY_TO_SHOOT).",
        ])

    if ref_block:
        prompt_parts.extend(["", ref_block])

    fidelity_value = "PASS or FAIL" if direction.ideation_mode == IdeationMode.DIRECTED else "PASS, FAIL, or N/A"
    prompt_parts.extend([
        "",
        "## REQUIRED MACHINE-READABLE VERDICT FOOTER",
        "Keep the complete human-readable evaluation above, then end the response with exactly this footer format:",
        "<SCRIPT_CRITIC_RESULT>",
        "PASS|PASS|8.5|9.0",
        "</SCRIPT_CRITIC_RESULT>",
        "Columns are structural_verdict|core_idea_fidelity|creative_effectiveness_score|technical_production_integrity_score.",
        "Structural verdict must be PASS, PASS_WITH_OPTIONAL_OPPORTUNITIES, REVISE, or FAIL.",
        f"Core Idea Fidelity must be {fidelity_value}.",
        "Both scores must be numeric from 0.0 through 10.0 with exactly one decimal place.",
        "Do not add any text after </SCRIPT_CRITIC_RESULT>.",
    ])

    user_prompt = "\n".join(prompt_parts)
    return system_prompt, user_prompt


# High-level agent invocation wrappers

def run_creator_concept_generation(
    brief: ContentBrief,
    references: Optional[Sequence[RetrievedReference]],
    executor: ModelExecutor,
    creative_direction: Optional[CreativeDirection] = None,
    stage: PipelineStage = PipelineStage.CREATOR_CONCEPT_GENERATION,
    project_root: Optional[Union[str, Path]] = None,
) -> AgentExecutionResult:
    """Invokes Creator Agent for concept generation, returning preserved raw output."""
    sys_prompt, user_prompt = build_creator_concept_context(
        brief=brief,
        references=references,
        creative_direction=creative_direction,
        stage=stage,
        project_root=project_root,
    )
    raw_output = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
    return AgentExecutionResult(
        role="creator",
        raw_output=raw_output,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        metadata={"pipeline_stage": stage.value, "reference_count": len(references or [])},
    )


def run_critic_concept_evaluation(
    brief: ContentBrief,
    creator_output: str,
    executor: ModelExecutor,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> AgentExecutionResult:
    """Invokes Critic Agent for concept evaluation with recommendation redaction."""
    sys_prompt, user_prompt = build_critic_concept_context(
        brief=brief,
        creator_output=creator_output,
        references=references,
        creative_direction=creative_direction,
        project_root=project_root,
    )
    raw_output = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
    return AgentExecutionResult(
        role="critic",
        raw_output=raw_output,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        metadata={"reference_count": len(references or [])},
    )


def run_critic_concept_verdict_repair(
    raw_evaluation: str,
    executor: ModelExecutor,
    system_prompt: str,
    creative_direction: Optional[CreativeDirection] = None,
) -> AgentExecutionResult:
    """Requests one format-only repair without reevaluating concepts."""
    direction = creative_direction or CreativeDirection()
    fidelity_value = "PASS or FAIL" if direction.ideation_mode == IdeationMode.DIRECTED else "PASS, FAIL, or N/A"
    user_prompt = "\n".join([
        "# CRITIC VERDICT FORMAT REPAIR — CONCEPTS",
        "This is a formatting-only repair. Do not reevaluate, revise, reinterpret, or invent any verdict.",
        "Use only verdicts already explicitly present in the original Critic evaluation below.",
        "Return only the exact block; do not include analysis, commentary, markdown fences, or other text.",
        "Required IDs: concept_1, concept_2, concept_3, exactly once each.",
        "Structural verdict: PASS, PASS_WITH_OPTIONAL_OPPORTUNITIES, REVISE, or FAIL.",
        f"Core Idea Fidelity: {fidelity_value}.",
        "<CRITIC_RESULTS>",
        "concept_1|STRUCTURAL_VERDICT|CORE_IDEA_FIDELITY",
        "concept_2|STRUCTURAL_VERDICT|CORE_IDEA_FIDELITY",
        "concept_3|STRUCTURAL_VERDICT|CORE_IDEA_FIDELITY",
        "</CRITIC_RESULTS>",
        "",
        "<ORIGINAL_CRITIC_EVALUATION>",
        raw_evaluation,
        "</ORIGINAL_CRITIC_EVALUATION>",
    ])
    raw_output = executor.execute(prompt=user_prompt, system_prompt=system_prompt)
    return AgentExecutionResult(
        role="critic",
        raw_output=raw_output,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        metadata={"format_repair": True, "evaluation_type": "concept"},
    )


def run_creator_script_generation(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    executor: ModelExecutor,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> AgentExecutionResult:
    """Invokes Creator Agent for script generation, returning preserved raw output."""
    sys_prompt, user_prompt = build_creator_script_context(
        brief=brief,
        selected_concept=selected_concept,
        references=references,
        creative_direction=creative_direction,
        project_root=project_root,
    )
    raw_output = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
    return AgentExecutionResult(
        role="creator",
        raw_output=raw_output,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        metadata={"concept_id": selected_concept.concept_id},
    )


def run_critic_script_evaluation(
    brief: ContentBrief,
    selected_concept: SelectedConceptState,
    candidate_script: str,
    executor: ModelExecutor,
    references: Optional[Sequence[RetrievedReference]] = None,
    creative_direction: Optional[CreativeDirection] = None,
    project_root: Optional[Union[str, Path]] = None,
) -> AgentExecutionResult:
    """Invokes Critic Agent for script evaluation, returning preserved raw output."""
    sys_prompt, user_prompt = build_critic_script_context(
        brief=brief,
        selected_concept=selected_concept,
        candidate_script=candidate_script,
        references=references,
        creative_direction=creative_direction,
        project_root=project_root,
    )
    raw_output = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
    return AgentExecutionResult(
        role="critic",
        raw_output=raw_output,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        metadata={"concept_id": selected_concept.concept_id},
    )


def run_critic_script_verdict_repair(
    raw_evaluation: str,
    executor: ModelExecutor,
    system_prompt: str,
    creative_direction: Optional[CreativeDirection] = None,
) -> AgentExecutionResult:
    """Requests one format-only repair without reevaluating the script."""
    direction = creative_direction or CreativeDirection()
    fidelity_value = "PASS or FAIL" if direction.ideation_mode == IdeationMode.DIRECTED else "PASS, FAIL, or N/A"
    user_prompt = "\n".join([
        "# CRITIC VERDICT FORMAT REPAIR — SCRIPT",
        "This is a formatting-only repair. Do not reevaluate, revise, reinterpret, or invent any verdict.",
        "Use only verdicts already explicitly present in the original Critic evaluation below.",
        "Return only the exact block; do not include analysis, commentary, markdown fences, or other text.",
        "Structural verdict: PASS, PASS_WITH_OPTIONAL_OPPORTUNITIES, REVISE, or FAIL.",
        f"Core Idea Fidelity: {fidelity_value}.",
        "Preserve the two numeric scores already stated in the evaluation; each must use one decimal place from 0.0 to 10.0.",
        "<SCRIPT_CRITIC_RESULT>",
        "STRUCTURAL_VERDICT|CORE_IDEA_FIDELITY|CREATIVE_SCORE|TECHNICAL_SCORE",
        "</SCRIPT_CRITIC_RESULT>",
        "",
        "<ORIGINAL_CRITIC_EVALUATION>",
        raw_evaluation,
        "</ORIGINAL_CRITIC_EVALUATION>",
    ])
    raw_output = executor.execute(prompt=user_prompt, system_prompt=system_prompt)
    return AgentExecutionResult(
        role="critic",
        raw_output=raw_output,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        metadata={"format_repair": True, "evaluation_type": "script"},
    )
