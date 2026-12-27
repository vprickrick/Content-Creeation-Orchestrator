"""
State and data models for Short-Form Content Orchestrator V1.

Implements the typed data structures, enums, schema-level validation,
and serialization/deserialization methods required for deterministic
orchestration between Creator V1.8, Critic V1.5, and the Human User.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# Enums

class RequestedCategory(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    AUTO = "AUTO"


class LockedCategory(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    UNLOCKED = "UNLOCKED"


class PsychologicalObjective(str, Enum):
    ATTENTION = "ATTENTION"
    ATTACHMENT = "ATTACHMENT"
    TRUST = "TRUST"
    UNLOCKED = "UNLOCKED"


class CreativeFreedom(str, Enum):
    FACTUAL_ONLY = "FACTUAL_ONLY"
    CONCEPT_PLACEHOLDERS_ALLOWED = "CONCEPT_PLACEHOLDERS_ALLOWED"
    EXPERIMENTAL = "EXPERIMENTAL"


class FactStatus(str, Enum):
    REAL_SUPPLIED = "REAL_SUPPLIED"
    CREATIVE_PLACEHOLDER = "CREATIVE_PLACEHOLDER"
    REENACTMENT_HYPOTHETICAL = "REENACTMENT_HYPOTHETICAL"
    VERIFY_BEFORE_PUBLISHING = "VERIFY_BEFORE_PUBLISHING"


class AssetStatus(str, Enum):
    ASSET_CONFIRMED = "ASSET_CONFIRMED"
    ASSET_UNKNOWN = "ASSET_UNKNOWN"
    NEEDS_CREATION = "NEEDS_CREATION"


class ScriptStatus(str, Enum):
    DIRECTION_SCRIPT = "DIRECTION_SCRIPT"
    READY_TO_SHOOT = "READY_TO_SHOOT"


class PublicationStatus(str, Enum):
    NOT_READY = "NOT_READY"
    READY_TO_PUBLISH = "READY_TO_PUBLISH"


class IdeationMode(str, Enum):
    OPEN = "OPEN"
    DIRECTED = "DIRECTED"


@dataclass
class CreativeDirection:
    """
    User-directed creative framing separating ideation mode (OPEN vs DIRECTED)
    from category and psychological objective.
    """
    ideation_mode: IdeationMode = IdeationMode.OPEN
    core_idea: Optional[str] = None
    must_preserve: List[str] = field(default_factory=list)
    desired_hook: Optional[str] = None
    desired_ending: Optional[str] = None
    must_avoid: List[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.ideation_mode, str):
            val = self.ideation_mode.strip().upper()
            if val in ("OPEN", "DIRECTED"):
                self.ideation_mode = IdeationMode(val)
            else:
                raise ValueError(f"Invalid ideation_mode '{self.ideation_mode}'. Must be 'OPEN' or 'DIRECTED'.")
        if self.core_idea is not None:
            self.core_idea = str(self.core_idea).strip() or None
        if self.ideation_mode == IdeationMode.DIRECTED:
            if not self.core_idea:
                raise ValueError("DIRECTED ideation mode requires 'core_idea' to be specified.")
        if self.must_preserve is None:
            self.must_preserve = []
        elif isinstance(self.must_preserve, str):
            self.must_preserve = [item.strip() for item in re.split(r"[\n,]+", self.must_preserve) if item.strip()]
        elif isinstance(self.must_preserve, (list, tuple)):
            self.must_preserve = [str(item).strip() for item in self.must_preserve if str(item).strip()]
        if self.must_avoid is None:
            self.must_avoid = []
        elif isinstance(self.must_avoid, str):
            self.must_avoid = [item.strip() for item in re.split(r"[\n,]+", self.must_avoid) if item.strip()]
        elif isinstance(self.must_avoid, (list, tuple)):
            self.must_avoid = [str(item).strip() for item in self.must_avoid if str(item).strip()]
        if self.desired_hook is not None:
            self.desired_hook = str(self.desired_hook).strip() or None
        if self.desired_ending is not None:
            self.desired_ending = str(self.desired_ending).strip() or None


class OperatingMode(str, Enum):
    INTERACTIVE = "INTERACTIVE"
    AUTONOMOUS = "AUTONOMOUS"


class PipelineStage(str, Enum):
    CONCEPT_INTAKE = "CONCEPT_INTAKE"
    CATEGORY_ROUTING = "CATEGORY_ROUTING"
    REFERENCE_RETRIEVAL = "REFERENCE_RETRIEVAL"
    CREATOR_CONCEPT_GENERATION = "CREATOR_CONCEPT_GENERATION"
    CRITIC_CONCEPT_EVALUATION = "CRITIC_CONCEPT_EVALUATION"
    CONCEPT_REVISION = "CONCEPT_REVISION"
    AWAITING_CONCEPT_SELECTION = "AWAITING_CONCEPT_SELECTION"
    SCRIPT_CONTEXT_CHECK = "SCRIPT_CONTEXT_CHECK"
    SCRIPT_GENERATION = "SCRIPT_GENERATION"
    CRITIC_SCRIPT_EVALUATION = "CRITIC_SCRIPT_EVALUATION"
    SCRIPT_REVISION = "SCRIPT_REVISION"
    SCRIPT_REVIEW = "SCRIPT_REVIEW"
    PLACEHOLDER_RESOLUTION = "PLACEHOLDER_RESOLUTION"
    READY_TO_SHOOT = "READY_TO_SHOOT"
    COMPLETED = "COMPLETED"


# Core component models

@dataclass
class ContentBrief:
    """
    Standardized intake brief capturing commercial intent, factual context,
    assets, and creative constraints across all 21 approved fields.
    """
    brand: str
    product: str
    business_goal: str = "UNKNOWN"
    requested_category: RequestedCategory = RequestedCategory.AUTO
    locked_category: LockedCategory = LockedCategory.UNLOCKED
    locked_objective: PsychologicalObjective = PsychologicalObjective.UNLOCKED
    audience: str = "UNKNOWN"
    platform: str = "UNKNOWN"
    desired_length: str = "UNKNOWN"
    tone: str = "UNKNOWN"
    product_facts: List[str] = field(default_factory=list)
    known_story_facts: List[str] = field(default_factory=list)
    available_assets: List[str] = field(default_factory=list)
    unknown_assets: List[str] = field(default_factory=list)
    creative_freedom: CreativeFreedom = CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED
    constraints: List[str] = field(default_factory=list)
    cta: str = "UNKNOWN"
    user_references: List[str] = field(default_factory=list)
    production_limitations: List[str] = field(default_factory=list)
    language: str = "en"
    other_notes: str = "UNKNOWN"

    def __post_init__(self):
        if isinstance(self.requested_category, str):
            self.requested_category = RequestedCategory(self.requested_category)
        if isinstance(self.locked_category, str):
            self.locked_category = LockedCategory(self.locked_category)
        if isinstance(self.locked_objective, str):
            self.locked_objective = PsychologicalObjective(self.locked_objective)
        if isinstance(self.creative_freedom, str):
            self.creative_freedom = CreativeFreedom(self.creative_freedom)


@dataclass
class ProvenanceItem:
    """Represents the epistemic status of an individual script claim."""
    claim: str
    fact_status: FactStatus
    notes: str = ""

    def __post_init__(self):
        if isinstance(self.fact_status, str):
            self.fact_status = FactStatus(self.fact_status)


@dataclass
class AssetItem:
    """Represents the physical existence status of a required media asset."""
    asset_name: str
    asset_status: AssetStatus
    description: str = ""

    def __post_init__(self):
        if isinstance(self.asset_status, str):
            self.asset_status = AssetStatus(self.asset_status)


@dataclass
class RetrievedReference:
    """
    Reference mechanism extracted from the authoritative library.
    Omits surface transcripts to prevent creative template contamination.
    """
    reference_id: str
    authoritative_abstract_mechanism: str
    forbidden_surface_elements: List[str] = field(default_factory=list)
    structural_architecture: str = ""
    why_this_works: str = ""
    strongest_elements: List[str] = field(default_factory=list)
    critic_use: str = ""

    def __post_init__(self):
        if not self.reference_id or not self.reference_id.strip():
            raise ValueError("RetrievedReference reference_id cannot be blank.")


@dataclass
class ConceptLoopState:
    """Tracks iterations and candidate outputs inside Loop A."""
    iteration_count: int = 0
    max_iterations: int = 1
    creator_concepts: List[Dict[str, Any]] = field(default_factory=list)
    creator_recommendation: Optional[str] = None
    critic_evaluations: List[Dict[str, Any]] = field(default_factory=list)
    revision_history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.max_iterations > 1:
            raise ValueError("ConceptLoopState max_iterations cannot exceed 1.")
        if self.iteration_count < 0:
            raise ValueError("ConceptLoopState iteration_count cannot be negative.")


@dataclass
class HumanSelectionState:
    """Stores the human concept selection at the Loop A gate."""
    selected_concept_id: Optional[str] = None
    selection_timestamp: Optional[str] = None
    user_notes: Optional[str] = None


@dataclass
class SelectedConceptState:
    """
    Frozen creative foundation for Script Mode.
    System-locked unless explicitly overridden by user.
    """
    concept_id: str
    concept_name: str
    primary_category: LockedCategory
    objective: PsychologicalObjective
    premise: str
    hook_mechanism: str
    progression: List[str] = field(default_factory=list)
    selected_amplifiers: List[str] = field(default_factory=list)
    payoff: str = ""
    brand_product_integration: str = ""
    reference_mechanisms: List[str] = field(default_factory=list)
    provenance: List[ProvenanceItem] = field(default_factory=list)
    assets: List[AssetItem] = field(default_factory=list)
    placeholders: List[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.primary_category, str):
            self.primary_category = LockedCategory(self.primary_category)
        if isinstance(self.objective, str):
            self.objective = PsychologicalObjective(self.objective)


@dataclass
class ScriptIteration:
    """One immutable Creator/Critic script-review round."""
    version: int
    creator_script: Dict[str, Any]
    critic_evaluation: Dict[str, Any]
    user_feedback: Optional[str] = None
    created_from_version: Optional[int] = None

    def __post_init__(self):
        if self.version < 1:
            raise ValueError("ScriptIteration version must be at least 1.")
        if self.created_from_version is not None and self.created_from_version < 1:
            raise ValueError("ScriptIteration created_from_version must be at least 1.")
        if self.user_feedback is not None:
            self.user_feedback = str(self.user_feedback).strip() or None
        for key, cls in (("provenance_items", ProvenanceItem), ("asset_items", AssetItem)):
            values = self.creator_script.get(key, [])
            self.creator_script[key] = [cls(**item) if isinstance(item, dict) else item for item in values]


@dataclass
class ScriptLoopState:
    """Tracks the human-controlled iterations and evaluations inside Loop B."""
    iteration_count: int = 0
    max_iterations: Optional[int] = None
    creator_script: Optional[Dict[str, Any]] = None
    critic_script_evaluation: Optional[Dict[str, Any]] = None
    iterations: List[ScriptIteration] = field(default_factory=list)
    approved_version: Optional[int] = None
    placeholder_resolutions: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.iteration_count < 0:
            raise ValueError("ScriptLoopState iteration_count cannot be negative.")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError("ScriptLoopState max_iterations must be positive when provided.")
        normalized: List[ScriptIteration] = []
        for item in self.iterations:
            normalized.append(ScriptIteration(**item) if isinstance(item, dict) else item)
        self.iterations = normalized
        # Backward compatibility for sessions saved before iteration history existed.
        if not self.iterations and self.creator_script:
            self.iterations = [
                ScriptIteration(
                    version=max(1, self.iteration_count + 1),
                    creator_script=self.creator_script,
                    critic_evaluation=self.critic_script_evaluation or {},
                )
            ]
        if self.iterations:
            self.creator_script = self.iterations[-1].creator_script
            self.critic_script_evaluation = self.iterations[-1].critic_evaluation
        if self.approved_version is not None:
            versions = {item.version for item in self.iterations}
            if self.approved_version not in versions:
                raise ValueError("ScriptLoopState approved_version must reference a stored iteration.")


@dataclass
class ReadinessMatrix:
    """
    Orthogonal readiness tracking separating script truth readiness
    from physical publication / asset readiness.
    """
    script_status: ScriptStatus = ScriptStatus.DIRECTION_SCRIPT
    publication_status: PublicationStatus = PublicationStatus.NOT_READY
    asset_confirmed: List[str] = field(default_factory=list)
    asset_unknown: List[str] = field(default_factory=list)
    needs_creation: List[str] = field(default_factory=list)
    unresolved_factual_claims: List[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.script_status, str):
            self.script_status = ScriptStatus(self.script_status)
        if isinstance(self.publication_status, str):
            self.publication_status = PublicationStatus(self.publication_status)


@dataclass
class UserOverrideEvent:
    """Audit record when user explicitly modifies a system-locked field."""
    revision: int
    timestamp: str
    field_changed: str
    old_value: Any
    new_value: Any
    reason: str = "USER_OVERRIDE"


@dataclass
class SystemLockedState:
    """
    System-locked parameters that cannot be silently mutated by Creator or Critic,
    but remain explicitly overridable by the Human User.
    """
    brand: str
    product: str
    business_goal: str = "UNKNOWN"
    locked_category: LockedCategory = LockedCategory.UNLOCKED
    locked_objective: PsychologicalObjective = PsychologicalObjective.UNLOCKED
    verified_product_facts: List[str] = field(default_factory=list)
    verified_story_facts: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    selected_concept_id: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.locked_category, str):
            self.locked_category = LockedCategory(self.locked_category)
        if isinstance(self.locked_objective, str):
            self.locked_objective = PsychologicalObjective(self.locked_objective)


@dataclass
class OrchestratorState:
    """
    Global state container preserved across all pipeline transitions.
    Provides complete JSON round-trip serialization and schema-level validation.
    """
    session_id: str
    content_brief: ContentBrief
    orchestrator_version: str = "1.0.0"
    creator_version: str = "1.8"
    critic_version: str = "1.5"
    reference_library_version: str = "2.0-canonical-25"
    operating_mode: OperatingMode = OperatingMode.INTERACTIVE
    pipeline_stage: PipelineStage = PipelineStage.CONCEPT_INTAKE
    state_revision: int = 0
    system_locked_state: Optional[SystemLockedState] = None
    user_override_history: List[UserOverrideEvent] = field(default_factory=list)
    retrieved_references: List[RetrievedReference] = field(default_factory=list)
    concept_loop: ConceptLoopState = field(default_factory=ConceptLoopState)
    human_selection: HumanSelectionState = field(default_factory=HumanSelectionState)
    selected_concept_state: Optional[SelectedConceptState] = None
    script_loop: ScriptLoopState = field(default_factory=ScriptLoopState)
    readiness_matrix: ReadinessMatrix = field(default_factory=ReadinessMatrix)
    unresolved_issues: List[str] = field(default_factory=list)
    debug_full_trace: bool = False
    creative_direction: CreativeDirection = field(default_factory=CreativeDirection)

    def __post_init__(self):
        if isinstance(self.operating_mode, str):
            self.operating_mode = OperatingMode(self.operating_mode)
        if isinstance(self.pipeline_stage, str):
            self.pipeline_stage = PipelineStage(self.pipeline_stage)
        if self.state_revision < 0:
            raise ValueError("OrchestratorState state_revision cannot be negative.")
        if (
            self.pipeline_stage in {PipelineStage.PLACEHOLDER_RESOLUTION, PipelineStage.READY_TO_SHOOT, PipelineStage.COMPLETED}
            and self.script_loop.iterations
            and self.script_loop.approved_version is None
        ):
            self.script_loop.approved_version = self.script_loop.iterations[-1].version

    def to_dict(self) -> Dict[str, Any]:
        """Convert state tree to a primitive dictionary, serializing all Enums."""
        def _serialize(obj: Any) -> Any:
            if isinstance(obj, Enum):
                return obj.value
            if isinstance(obj, list):
                return [_serialize(item) for item in obj]
            if isinstance(obj, dict):
                return {k: _serialize(v) for k, v in obj.items()}
            if hasattr(obj, "__dataclass_fields__"):
                return {k: _serialize(getattr(obj, k)) for k in obj.__dataclass_fields__}
            return obj

        return _serialize(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize state to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OrchestratorState:
        """Reconstruct OrchestratorState from a dictionary."""
        d = dict(data)
        
        # Reconstruct ContentBrief
        if isinstance(d.get("content_brief"), dict):
            d["content_brief"] = ContentBrief(**d["content_brief"])

        # Reconstruct SystemLockedState
        if isinstance(d.get("system_locked_state"), dict):
            d["system_locked_state"] = SystemLockedState(**d["system_locked_state"])

        # Reconstruct UserOverrideHistory
        if isinstance(d.get("user_override_history"), list):
            d["user_override_history"] = [
                UserOverrideEvent(**item) if isinstance(item, dict) else item
                for item in d["user_override_history"]
            ]

        # Reconstruct RetrievedReferences
        if isinstance(d.get("retrieved_references"), list):
            d["retrieved_references"] = [
                RetrievedReference(**item) if isinstance(item, dict) else item
                for item in d["retrieved_references"]
            ]

        # Reconstruct ConceptLoopState
        if isinstance(d.get("concept_loop"), dict):
            d["concept_loop"] = ConceptLoopState(**d["concept_loop"])

        # Reconstruct HumanSelectionState
        if isinstance(d.get("human_selection"), dict):
            d["human_selection"] = HumanSelectionState(**d["human_selection"])

        # Reconstruct SelectedConceptState
        if isinstance(d.get("selected_concept_state"), dict):
            sc_data = dict(d["selected_concept_state"])
            if "provenance" in sc_data and isinstance(sc_data["provenance"], list):
                sc_data["provenance"] = [
                    ProvenanceItem(**item) if isinstance(item, dict) else item
                    for item in sc_data["provenance"]
                ]
            if "assets" in sc_data and isinstance(sc_data["assets"], list):
                sc_data["assets"] = [
                    AssetItem(**item) if isinstance(item, dict) else item
                    for item in sc_data["assets"]
                ]
            d["selected_concept_state"] = SelectedConceptState(**sc_data)

        # Reconstruct ScriptLoopState
        if isinstance(d.get("script_loop"), dict):
            loop_data = dict(d["script_loop"])
            if isinstance(loop_data.get("iterations"), list):
                loop_data["iterations"] = [
                    ScriptIteration(**item) if isinstance(item, dict) else item
                    for item in loop_data["iterations"]
                ]
            d["script_loop"] = ScriptLoopState(**loop_data)

        # Reconstruct ReadinessMatrix
        if isinstance(d.get("readiness_matrix"), dict):
            d["readiness_matrix"] = ReadinessMatrix(**d["readiness_matrix"])

        # Reconstruct CreativeDirection
        if isinstance(d.get("creative_direction"), dict):
            d["creative_direction"] = CreativeDirection(**d["creative_direction"])
        elif d.get("creative_direction") is None:
            d["creative_direction"] = CreativeDirection()

        return cls(**d)

    @classmethod
    def from_json(cls, json_str: str) -> OrchestratorState:
        """Parse JSON string into a validated OrchestratorState."""
        return cls.from_dict(json.loads(json_str))
