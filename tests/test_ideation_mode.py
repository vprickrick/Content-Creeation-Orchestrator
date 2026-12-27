"""
Unit and integration tests for IDEATION MODE (OPEN vs DIRECTED) in Orchestrator V1.
Covers all 27 specified test requirements.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from orchestrator.agent_harness import (
    AgentExecutionResult,
    FakeModelExecutor,
    build_creator_concept_context,
    build_creator_script_context,
    build_critic_concept_context,
    build_critic_script_context,
)
from orchestrator.brief_normalizer import (
    extract_creative_direction,
    normalize_content_brief,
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
    PsychologicalObjective,
    PublicationStatus,
    ReadinessMatrix,
    RequestedCategory,
    RetrievedReference,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
)
from orchestrator.pipeline import (
    build_creator_revision_context,
    init_orchestrator_state,
    parse_critic_evaluations,
    route_category,
    run_concept_loop,
)
from orchestrator.runtime import (
    format_concept_selection_display,
    resume_session,
    start_session,
)
from orchestrator.script_pipeline import (
    approve_script_iteration,
    build_creator_script_revision_context,
    parse_critic_script_evaluation,
    run_script_loop,
)


class SequentialExecutor(FakeModelExecutor):
    """Sequential executor returning canned responses in order."""
    def __init__(self, responses: List[str]):
        super().__init__()
        self.response_list = list(responses)
        self.idx = 0

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        self.call_history.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.idx < len(self.response_list):
            res = self.response_list[self.idx]
            self.idx += 1
            return res
        return self.default_response


SAMPLE_CREATOR_3_CONCEPTS = """
## Concept 1: The Lab Test
- **Primary Category:** Category B
- **Psychological Objective:** Attachment
- **Core Premise:** Showing our engineering testing process.
- **Hook Mechanism:** Bold visual test apparatus.
- **Amplifiers:** Macro camera.
- **Payoff:** Clear insight into build quality.
- **Provenance Notes:** [REAL_SUPPLIED] Lab is in Boston.
- **Assets:** [NEEDS_CREATION] Footage of test rig.

## Concept 2: The Customer Bug Hunt
- **Primary Category:** Category B
- **Psychological Objective:** Attachment
- **Core Premise:** Tracing a weird customer issue step-by-step.
- **Hook Mechanism:** Split screen of code vs product.
- **Amplifiers:** Fast cuts.
- **Payoff:** Found the bug and fixed it.
- **Provenance Notes:** [REAL_SUPPLIED] Bug occurred in June.
- **Assets:** [NEEDS_CREATION] Screen recording.

## Concept 3: The Gas Investigation
- **Primary Category:** Category B
- **Psychological Objective:** Attachment
- **Core Premise:** Investigating customer complaints about bloating.
- **Hook Mechanism:** Sticky note on monitor.
- **Amplifiers:** Voiceover pacing.
- **Payoff:** Discovered formulation adjustment.
- **Provenance Notes:** [REAL_SUPPLIED] Customer reported bloating.
- **Assets:** [NEEDS_CREATION] Talking head.
"""

SAMPLE_CRITIC_ALL_PASS_WITH_FIDELITY = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS
"""

SAMPLE_CRITIC_ALL_FAIL_FIDELITY = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** FAIL
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** FAIL
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** FAIL
## 10. FINAL VERDICT
PASS
"""

SAMPLE_CREATOR_SCRIPT = """
# 1. Hook
Close-up on sticky note on monitor: "Bloating investigation".

# 2. Spoken Dialogue
We had three customers email us last week asking why they felt bloated after eating our chocolate.

# 3. On-Screen Text
Investigation Day 1

# 4. Visual Actions
Engineer walks into lab, opens freezer, examines batch records.

# 5. Payoff
It wasn't the cocoa—it was the soluble tapioca fiber batch.

# 6. Call to Action
Check your lot numbers at northstarlab.example.

# 7. Provenance Notes
- [REAL_SUPPLIED] Customers emailed about bloating.

# 8. Assets
- [NEEDS_CREATION] Sticky note prop
- [NEEDS_CREATION] Freezer b-roll
"""


class TestIdeationMode(unittest.TestCase):
    """Test suite covering the 27 requirements for Ideation Mode."""

    def setUp(self):
        self.base_brief = {
            "brand": "Northstar Lab",
            "product": "Protein Bar",
            "business_goal": "Show behind the scenes process",
            "requested_category": "B",
            "product_facts": ["Zero sugar", "Made with pea protein"],
            "known_story_facts": ["Founded in 2022"],
            "constraints": ["No medical claims"],
        }

    # 1. ideation_mode defaults to OPEN when omitted
    def test_01_ideation_mode_defaults_to_open_when_omitted(self):
        direction = extract_creative_direction(self.base_brief)
        self.assertEqual(direction.ideation_mode, IdeationMode.OPEN)
        self.assertIsNone(direction.core_idea)
        self.assertEqual(direction.must_preserve, [])

    # 2. OPEN mode accepts normal brief and runs unchanged
    def test_02_open_mode_accepts_normal_brief_and_runs_unchanged(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "OPEN"
        direction = extract_creative_direction(brief_data)
        self.assertEqual(direction.ideation_mode, IdeationMode.OPEN)

        executor = SequentialExecutor([SAMPLE_CREATOR_3_CONCEPTS, SAMPLE_CRITIC_ALL_PASS_WITH_FIDELITY])
        res = run_concept_loop(brief_data, executor=executor, creative_direction=direction)
        self.assertEqual(res.checkpoint, "AWAITING_CONCEPT_SELECTION")
        self.assertEqual(len(res.state.concept_loop.creator_concepts), 3)

    # 3. DIRECTED mode without core_idea fails normalization / validation with clear error
    def test_03_directed_mode_without_core_idea_fails_normalization_validation(self):
        invalid_brief_1 = dict(self.base_brief)
        invalid_brief_1["ideation_mode"] = "DIRECTED"

        with self.assertRaises(ValueError) as ctx1:
            extract_creative_direction(invalid_brief_1)
        self.assertIn("core_idea", str(ctx1.exception).lower())

        invalid_brief_2 = dict(self.base_brief)
        invalid_brief_2["ideation_mode"] = "DIRECTED"
        invalid_brief_2["core_idea"] = "   "

        with self.assertRaises(ValueError) as ctx2:
            extract_creative_direction(invalid_brief_2)
        self.assertIn("core_idea", str(ctx2.exception).lower())

    # 4. DIRECTED mode with valid core_idea populates CreativeDirection
    def test_04_directed_mode_with_valid_core_idea_populates_creative_direction(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "DIRECTED"
        brief_data["core_idea"] = "Investigating customer complaints about gas."
        direction = extract_creative_direction(brief_data)
        self.assertEqual(direction.ideation_mode, IdeationMode.DIRECTED)
        self.assertEqual(direction.core_idea, "Investigating customer complaints about gas.")

    # 5. Optional direction fields populate correctly
    def test_05_optional_direction_fields_populate_correctly(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "DIRECTED"
        brief_data["core_idea"] = "Investigating gas complaints"
        brief_data["must_preserve"] = ["Lab whiteboard", "Real customer email"]
        brief_data["desired_hook"] = "Sticky note on camera lens"
        brief_data["desired_ending"] = "Found the culprit ingredient"
        brief_data["must_avoid"] = ["Toilet humor", "Slapstick"]

        direction = extract_creative_direction(brief_data)
        self.assertEqual(direction.must_preserve, ["Lab whiteboard", "Real customer email"])
        self.assertEqual(direction.desired_hook, "Sticky note on camera lens")
        self.assertEqual(direction.desired_ending, "Found the culprit ingredient")
        self.assertEqual(direction.must_avoid, ["Toilet humor", "Slapstick"])

    # 6. Extra direction fields normalize list/string inputs cleanly
    def test_06_extra_direction_fields_normalize_list_string_inputs_cleanly(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "DIRECTED"
        brief_data["core_idea"] = "   Gas investigation   "
        # pass string instead of list for must_preserve and must_avoid
        brief_data["must_preserve"] = "Lab whiteboard\nReal email"
        brief_data["must_avoid"] = "Slapstick, Bathroom jokes"

        direction = extract_creative_direction(brief_data)
        self.assertEqual(direction.core_idea, "Gas investigation")
        self.assertIn("Lab whiteboard", direction.must_preserve)
        self.assertIn("Real email", direction.must_preserve)
        self.assertIn("Slapstick", direction.must_avoid)
        self.assertIn("Bathroom jokes", direction.must_avoid)

    # 7. OrchestratorState serialization (to_dict / from_dict) round-trips CreativeDirection
    def test_07_orchestrator_state_serialization_round_trips_creative_direction(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Testing batch variation",
            must_preserve=["Scale calibration"],
            desired_hook="Dial spinning out of control",
            desired_ending="Found the issue",
            must_avoid=["Exaggerations"],
        )
        state = init_orchestrator_state(brief, creative_direction=direction)
        serialized = state.to_dict()
        restored = OrchestratorState.from_dict(serialized)

        self.assertIsNotNone(restored.creative_direction)
        self.assertEqual(restored.creative_direction.ideation_mode, IdeationMode.DIRECTED)
        self.assertEqual(restored.creative_direction.core_idea, "Testing batch variation")
        self.assertEqual(restored.creative_direction.must_preserve, ["Scale calibration"])
        self.assertEqual(restored.creative_direction.desired_hook, "Dial spinning out of control")
        self.assertEqual(restored.creative_direction.desired_ending, "Found the issue")
        self.assertEqual(restored.creative_direction.must_avoid, ["Exaggerations"])

    # 8. Legacy serialized state without creative_direction deserializes to OPEN
    def test_08_legacy_serialized_state_without_creative_direction_deserializes_to_open(self):
        brief = normalize_content_brief(self.base_brief)
        state = init_orchestrator_state(brief)
        serialized = state.to_dict()
        # Remove creative_direction to simulate old state
        del serialized["creative_direction"]

        restored = OrchestratorState.from_dict(serialized)
        self.assertIsNotNone(restored.creative_direction)
        self.assertEqual(restored.creative_direction.ideation_mode, IdeationMode.OPEN)
        self.assertIsNone(restored.creative_direction.core_idea)

    # 9. Creator concept prompt in OPEN mode specifies inventing concepts
    def test_09_creator_concept_prompt_in_open_mode_specifies_inventing_concepts(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(ideation_mode=IdeationMode.OPEN)
        sys_p, user_p = build_creator_concept_context(brief, creative_direction=direction)
        self.assertIn("OPEN IDEATION MODE", user_p)
        self.assertIn("creator role: invent concepts", user_p.lower())

    # 10. Creator concept prompt in DIRECTED mode specifies developing executions of supplied core idea
    def test_10_creator_concept_prompt_in_directed_mode_specifies_developing_executions(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="How we solved the bloating mystery",
        )
        sys_p, user_p = build_creator_concept_context(brief, creative_direction=direction)
        self.assertIn("DIRECTED IDEATION MODE", user_p)
        self.assertIn("How we solved the bloating mystery", user_p)
        self.assertIn("Do NOT replace the premise", user_p)

    # 11. Creator concept prompt in DIRECTED mode contains all supplied anchors
    def test_11_creator_concept_prompt_in_directed_mode_contains_all_supplied_anchors(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Investigating gas complaints",
            must_preserve=["Whiteboard formula", "Customer email"],
            desired_hook="Handheld cam running to desk",
            desired_ending="Batch resolved",
            must_avoid=["Gross imagery"],
        )
        sys_p, user_p = build_creator_concept_context(brief, creative_direction=direction)
        self.assertIn("Investigating gas complaints", user_p)
        self.assertIn("Whiteboard formula", user_p)
        self.assertIn("Customer email", user_p)
        self.assertIn("Handheld cam running to desk", user_p)
        self.assertIn("Batch resolved", user_p)
        self.assertIn("Gross imagery", user_p)

    # 12. Creator concept prompt in DIRECTED mode contains mechanism-only reference constraint
    def test_12_creator_concept_prompt_in_directed_mode_contains_mechanism_only_reference_constraint(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Investigating complaints",
        )
        ref = RetrievedReference(
            reference_id="B1",
            authoritative_abstract_mechanism="Documenting an urgent issue unfold in real time",
            forbidden_surface_elements=["coffee mugs", "specific names"],
        )
        sys_p, user_p = build_creator_concept_context(brief, references=[ref], creative_direction=direction)
        self.assertIn("Supplied Core Idea > Category Objective > Reference Mechanism", user_p)

    # 13. Critic concept prompt in OPEN mode does not mandate core idea fidelity audit
    def test_13_critic_concept_prompt_in_open_mode_does_not_mandate_fidelity_audit(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(ideation_mode=IdeationMode.OPEN)
        sys_p, user_p = build_critic_concept_context(brief, SAMPLE_CREATOR_3_CONCEPTS, creative_direction=direction)
        self.assertNotIn("DIRECTED IDEATION MODE AUDIT", user_p)

    # 14. Critic concept prompt in DIRECTED mode instructs core idea fidelity audit
    def test_14_critic_concept_prompt_in_directed_mode_instructs_fidelity_audit(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Testing formulation for gas",
        )
        sys_p, user_p = build_critic_concept_context(brief, SAMPLE_CREATOR_3_CONCEPTS, creative_direction=direction)
        self.assertIn("DIRECTED IDEATION MODE AUDIT", user_p)
        self.assertIn("CORE IDEA FIDELITY", user_p)
        self.assertIn("Testing formulation for gas", user_p)

    # 15. Critic concept parser extracts CORE IDEA FIDELITY: PASS
    def test_15_critic_concept_parser_extracts_fidelity_pass(self):
        critic_output = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS
"""
        evals = parse_critic_evaluations(critic_output)
        self.assertEqual(len(evals), 3)
        for ev in evals:
            self.assertEqual(ev["core_idea_fidelity"], "PASS")

    # 16. Critic concept parser extracts CORE IDEA FIDELITY: FAIL
    def test_16_critic_concept_parser_extracts_fidelity_fail(self):
        critic_output = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** FAIL
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** PASS
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
- **Core Idea Fidelity:** FAIL
## 10. FINAL VERDICT
PASS
"""
        evals = parse_critic_evaluations(critic_output)
        self.assertEqual(evals[0]["core_idea_fidelity"], "FAIL")
        self.assertEqual(evals[1]["core_idea_fidelity"], "PASS")
        self.assertEqual(evals[2]["core_idea_fidelity"], "FAIL")

    # 17. Creator revision prompt in DIRECTED mode preserves supplied core idea
    def test_17_creator_revision_prompt_in_directed_mode_preserves_supplied_core_idea(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Investigating gas complaints",
        )
        sys_p, user_p = build_creator_revision_context(
            brief=brief,
            original_concepts_text=SAMPLE_CREATOR_3_CONCEPTS,
            critic_feedback=SAMPLE_CRITIC_ALL_PASS_WITH_FIDELITY,
            creative_direction=direction,
        )
        self.assertIn("DIRECTED IDEATION MODE REVISION ANCHORS", user_p)
        self.assertIn("Investigating gas complaints", user_p)
        self.assertIn("CRITICAL DIRECTED REVISION CONSTRAINT", user_p)

    # 18. Concept loop revision triggers if all concepts fail core idea fidelity in DIRECTED mode
    def test_18_concept_loop_revision_triggers_if_all_concepts_fail_fidelity_in_directed_mode(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "DIRECTED"
        brief_data["core_idea"] = "Investigating customer bloating complaints"
        direction = extract_creative_direction(brief_data)

        # 1. Creator first pass -> 2. Critic returns all PASS structural but all FAIL fidelity
        # 3. Creator revision pass -> 4. Critic returns all PASS fidelity
        executor = SequentialExecutor([
            SAMPLE_CREATOR_3_CONCEPTS,
            SAMPLE_CRITIC_ALL_FAIL_FIDELITY,
            SAMPLE_CREATOR_3_CONCEPTS,
            SAMPLE_CRITIC_ALL_PASS_WITH_FIDELITY,
        ])
        res = run_concept_loop(brief_data, executor=executor, creative_direction=direction)
        self.assertEqual(res.creator_call_count, 2)
        self.assertEqual(res.critic_call_count, 2)
        self.assertEqual(res.state.concept_loop.iteration_count, 1)

    # 19. Concept selection display in OPEN mode shows Ideation Mode: OPEN and ## Concept
    def test_19_concept_selection_display_in_open_mode_shows_mode_and_concept_labels(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(ideation_mode=IdeationMode.OPEN)
        state = init_orchestrator_state(brief, creative_direction=direction)
        state.concept_loop.creator_concepts = [
            {"concept_id": "concept_1", "concept_name": "Idea Alpha"},
            {"concept_id": "concept_2", "concept_name": "Idea Beta"},
            {"concept_id": "concept_3", "concept_name": "Idea Gamma"},
        ]
        display = format_concept_selection_display(state)
        self.assertIn("Ideation Mode: OPEN", display)
        self.assertIn("Creator Role:  Invent concepts", display)
        self.assertIn("## Concept 1: Idea Alpha", display)
        self.assertIn("## Concept 2: Idea Beta", display)
        self.assertIn("## Concept 3: Idea Gamma", display)

    # 20. Concept selection display in DIRECTED mode shows Ideation Mode: DIRECTED, core idea, must preserve, ## Execution, and fidelity status
    def test_20_concept_selection_display_in_directed_mode_shows_mode_core_idea_must_preserve_execution_labels_and_fidelity(self):
        brief = normalize_content_brief(self.base_brief)
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Bloating diagnosis",
            must_preserve=["Batch logs"],
        )
        state = init_orchestrator_state(brief, creative_direction=direction)
        state.concept_loop.creator_concepts = [
            {"concept_id": "concept_1", "concept_name": "Execution Alpha"},
            {"concept_id": "concept_2", "concept_name": "Execution Beta"},
            {"concept_id": "concept_3", "concept_name": "Execution Gamma"},
        ]
        state.concept_loop.critic_evaluations = [
            {"concept_id": "concept_1", "structural_verdict": "PASS", "core_idea_fidelity": "PASS"},
            {"concept_id": "concept_2", "structural_verdict": "PASS", "core_idea_fidelity": "FAIL"},
            {"concept_id": "concept_3", "structural_verdict": "PASS", "core_idea_fidelity": "PASS"},
        ]
        display = format_concept_selection_display(state)
        self.assertIn("Ideation Mode: DIRECTED", display)
        self.assertIn("Creator Role:  Develop executions of supplied idea", display)
        self.assertIn("Core Idea:     Bloating diagnosis", display)
        self.assertIn("Must Preserve: Batch logs", display)
        self.assertIn("## Execution 1: Execution Alpha", display)
        self.assertIn("Core Idea Fidelity: PASS", display)
        self.assertIn("## Execution 2: Execution Beta", display)
        self.assertIn("Core Idea Fidelity: FAIL", display)

    # 21. Status command outputs ideation mode (and core idea for directed)
    def test_21_status_command_outputs_ideation_mode_and_core_idea_for_directed(self):
        brief_data = dict(self.base_brief)
        brief_data["ideation_mode"] = "DIRECTED"
        brief_data["core_idea"] = "Investigating customer complaints"
        direction = extract_creative_direction(brief_data)

        executor = SequentialExecutor([SAMPLE_CREATOR_3_CONCEPTS, SAMPLE_CRITIC_ALL_PASS_WITH_FIDELITY])
        res = start_session(brief_data, executor=executor, creative_direction=direction)
        sid = res.session_id

        # Resume / status inspect
        status_res = resume_session(sid)
        self.assertIn("Ideation Mode: DIRECTED", status_res.display_payload)
        self.assertIn("Core Idea:     Investigating customer complaints", status_res.display_payload)

    # 22. Creator script prompt in DIRECTED mode retains supplied core idea and anchors
    def test_22_creator_script_prompt_in_directed_mode_retains_core_idea_and_anchors(self):
        brief = normalize_content_brief(self.base_brief)
        selected = SelectedConceptState(
            concept_id="concept_3",
            concept_name="Gas Investigation",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Investigating customer complaints about bloating.",
            hook_mechanism="Sticky note on monitor.",
            payoff="Found formulation fix.",
        )
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Customer bloating complaint investigation",
            must_preserve=["Lab whiteboard"],
        )
        sys_p, user_p = build_creator_script_context(brief, selected, creative_direction=direction)
        self.assertTrue("DIRECTED CREATIVE ANCHORS" in user_p or "DIRECTED IDEATION ANCHORS" in user_p)
        self.assertIn("Customer bloating complaint investigation", user_p)
        self.assertIn("Lab whiteboard", user_p)

    # 23. Critic script prompt in DIRECTED mode instructs core idea fidelity audit
    def test_23_critic_script_prompt_in_directed_mode_instructs_fidelity_audit(self):
        brief = normalize_content_brief(self.base_brief)
        selected = SelectedConceptState(
            concept_id="concept_3",
            concept_name="Gas Investigation",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Investigating customer complaints about bloating.",
            hook_mechanism="Sticky note on monitor.",
            payoff="Found formulation fix.",
        )
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Customer bloating complaint investigation",
        )
        sys_p, user_p = build_critic_script_context(brief, selected, SAMPLE_CREATOR_SCRIPT, creative_direction=direction)
        self.assertTrue("DIRECTED CREATIVE ANCHORS AUDIT" in user_p or "DIRECTED IDEATION SCRIPT AUDIT" in user_p)
        self.assertIn("CORE IDEA FIDELITY", user_p)
        self.assertIn("Customer bloating complaint investigation", user_p)

    # 24. Critic script parser extracts CORE IDEA FIDELITY PASS/FAIL
    def test_24_critic_script_parser_extracts_core_idea_fidelity_pass_and_fail(self):
        critic_pass = """
## VERDICT: PASS
- **Core Idea Fidelity:** PASS
- **Structural Issues:** None
- **Optional Opportunities:** None
"""
        res_pass = parse_critic_script_evaluation(critic_pass)
        self.assertEqual(res_pass["core_idea_fidelity"], "PASS")

        critic_fail = """
## VERDICT: PASS
- **Core Idea Fidelity:** FAIL
- **Structural Issues:** Script wandered into unrelated topics
"""
        res_fail = parse_critic_script_evaluation(critic_fail)
        self.assertEqual(res_fail["core_idea_fidelity"], "FAIL")

    # 25. Script loop blocks READY_TO_SHOOT if Critic marks CORE IDEA FIDELITY: FAIL in DIRECTED mode
    def test_25_script_loop_blocks_ready_to_shoot_if_critic_marks_fidelity_fail(self):
        brief = normalize_content_brief(self.base_brief)
        selected = SelectedConceptState(
            concept_id="concept_3",
            concept_name="Gas Investigation",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Investigating customer complaints about bloating.",
            hook_mechanism="Sticky note on monitor.",
            payoff="Found formulation fix.",
        )
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Customer bloating complaint investigation",
        )
        state = init_orchestrator_state(brief, creative_direction=direction)
        state.pipeline_stage = PipelineStage.SCRIPT_CONTEXT_CHECK
        state.selected_concept_state = selected
        state.system_locked_state.selected_concept_id = "concept_3"

        critic_resp_fidelity_fail = """
## VERDICT: PASS
- **Core Idea Fidelity:** FAIL
- **Structural Issues:** None
- **Optional Opportunities:** None
"""
        executor = SequentialExecutor([SAMPLE_CREATOR_SCRIPT, critic_resp_fidelity_fail])
        res = approve_script_iteration(run_script_loop(state, executor=executor).state)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertNotEqual(res.state.pipeline_stage, PipelineStage.READY_TO_SHOOT)

    # 26. Script loop sets blocking reason CORE_IDEA_DRIFT when fidelity fails
    def test_26_script_loop_sets_blocking_reason_core_idea_drift(self):
        brief = normalize_content_brief(self.base_brief)
        selected = SelectedConceptState(
            concept_id="concept_3",
            concept_name="Gas Investigation",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Investigating customer complaints about bloating.",
            hook_mechanism="Sticky note on monitor.",
            payoff="Found formulation fix.",
        )
        direction = CreativeDirection(
            ideation_mode=IdeationMode.DIRECTED,
            core_idea="Customer bloating complaint investigation",
        )
        state = init_orchestrator_state(brief, creative_direction=direction)
        state.pipeline_stage = PipelineStage.SCRIPT_CONTEXT_CHECK
        state.selected_concept_state = selected
        state.system_locked_state.selected_concept_id = "concept_3"

        critic_resp_fidelity_fail = """
## VERDICT: PASS
- **Core Idea Fidelity:** FAIL
- **Structural Issues:** None
- **Optional Opportunities:** None
"""
        executor = SequentialExecutor([SAMPLE_CREATOR_SCRIPT, critic_resp_fidelity_fail])
        res = approve_script_iteration(run_script_loop(state, executor=executor).state)
        self.assertTrue(any("CORE_IDEA_DRIFT" in r for r in res.blocking_reasons))

    # 27. Category routing operates identically in OPEN and DIRECTED modes
    def test_27_category_routing_operates_identically_in_open_and_directed_modes(self):
        open_brief_data = dict(self.base_brief)
        open_brief_data["ideation_mode"] = "OPEN"
        open_brief = normalize_content_brief(open_brief_data)
        open_routing = route_category(open_brief)

        directed_brief_data = dict(self.base_brief)
        directed_brief_data["ideation_mode"] = "DIRECTED"
        directed_brief_data["core_idea"] = "Solving customer issue"
        directed_brief = normalize_content_brief(directed_brief_data)
        directed_routing = route_category(directed_brief)

        self.assertEqual(open_routing.category, directed_routing.category)
        self.assertEqual(open_routing.objective, directed_routing.objective)
        self.assertEqual(open_routing.scores, directed_routing.scores)


if __name__ == "__main__":
    unittest.main()
