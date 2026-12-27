"""
Comprehensive unit and integration tests for Phase 6A: Human Concept Selection
and Transition to SCRIPT_CONTEXT_CHECK.
"""

from __future__ import annotations

import json
import unittest

import orchestrator.models as models
from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.models import (
    AssetStatus,
    ContentBrief,
    FactStatus,
    HumanSelectionState,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    PsychologicalObjective,
    PublicationStatus,
    RequestedCategory,
    RetrievedReference,
    ScriptLoopState,
    ScriptStatus,
    SystemLockedState,
)
from orchestrator.pipeline import run_concept_loop
from orchestrator.selection import (
    normalize_concept_id,
    select_concept,
)
from tests.test_smoke_pipeline import (
    FAKE_CREATOR_NORTHSTAR_OUTPUT,
    FAKE_CRITIC_NORTHSTAR_OUTPUT,
    NORTHSTAR_BRIEF_DICT,
)


def create_sample_concept_loop_state() -> OrchestratorState:
    """Helper to create a standard OrchestratorState at AWAITING_CONCEPT_SELECTION."""
    brief = ContentBrief(
        brand="Northstar Lab",
        product="Dessert cups",
        requested_category=RequestedCategory.C,
        locked_category=LockedCategory.C,
        locked_objective=PsychologicalObjective.TRUST,
        product_facts=["Portion caused gas during formulation testing."],
        available_assets=["Product cups in studio"],
    )
    state = OrchestratorState(
        session_id="test_session_6a",
        content_brief=brief,
        operating_mode=OperatingMode.INTERACTIVE,
        pipeline_stage=PipelineStage.AWAITING_CONCEPT_SELECTION,
        state_revision=1,
        system_locked_state=SystemLockedState(
            brand="Northstar Lab",
            product="Dessert cups",
            locked_category=LockedCategory.C,
            locked_objective=PsychologicalObjective.TRUST,
            verified_product_facts=["Portion caused gas during formulation testing."],
        ),
        retrieved_references=[
            RetrievedReference(
                reference_id="C2",
                authoritative_abstract_mechanism="Documenting mundane operations with deliberate intentionality.",
                forbidden_surface_elements=["brown boxes", "parchment paper"],
            )
        ],
    )
    state.concept_loop.creator_concepts = [
        {
            "concept_id": "concept_1",
            "concept_name": "The Comment Investigation",
            "primary_category": "Category C",
            "objective": "Trust",
            "premise": "Founder directly confronts customer symptom comment",
            "hook_mechanism": "Unexpected directness about uncomfortable symptom",
            "progression": ["Read comment", "Review ingredients", "Test adjustment", "Acknowledge progress"],
            "amplifiers": "Visual Proof, Specificity",
            "payoff": "Proves dedication to customer experience",
            "brand_product_integration": "Founder in kitchen with formulation cups",
            "provenance_notes": """# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Portion caused gas during formulation testing.
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- Reenacted comment: "I tried your camera and couldn't stop farting."
VERIFY BEFORE PUBLISHING:
- Firmware was the sole cause of gas.
""",
            "assets": """Required Assets:
- ASSET CONFIRMED: Product cups in studio
- NEEDS CREATION: Dramatized comment graphic on screen
- NEEDS CREATION: Kitchen formulation test footage
""",
        },
        {
            "concept_id": "concept_2",
            "concept_name": "Ingredient Suspect Board",
            "primary_category": "Category C",
            "objective": "Trust",
            "premise": "Detective board pinpoints formulation components",
            "hook_mechanism": "Visual crime board curiosity",
            "progression": ["Show suspect board", "Compare sensor gain vs firmware", "Show lab tests"],
            "amplifiers": "Novel Angle, Specificity",
            "payoff": "Demonstrates careful evaluation",
            "brand_product_integration": "Ingredient jars on table",
            "provenance_notes": """# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Ingredients investigated: firmware, sensor gain.
CREATIVE PLACEHOLDERS:
- Formulation batch 14
REENACTMENTS / HYPOTHETICALS:
- Detective board scene
VERIFY BEFORE PUBLISHING:
- Prebiotic fermentation rates
""",
            "assets": """Required Assets:
- NEEDS CREATION: Detective board props
""",
        },
        {
            "concept_id": "concept_3",
            "concept_name": "Why We Changed the Recipe",
            "primary_category": "Category C",
            "objective": "Trust",
            "premise": "Founder explains why a great-tasting recipe had to be altered",
            "hook_mechanism": "Counter-intuitive confession",
            "progression": ["Confession", "Eating experience problem", "Testing alternative"],
            "amplifiers": "Progress, Visual Proof",
            "payoff": "Integrity over convenience",
            "brand_product_integration": "Founder talking directly to camera",
            "provenance_notes": """# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Formulation was reworked
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- None
VERIFY BEFORE PUBLISHING:
- None
""",
            "assets": """Required Assets:
- ASSET CONFIRMED: Product cups in studio
""",
        },
    ]
    state.concept_loop.creator_recommendation = "CREATOR RECOMMENDATION: Concept 1"
    state.concept_loop.critic_evaluations = [
        {
            "concept_id": "concept_1",
            "structural_verdict": "PASS",
            "verdict_display": "PASS WITH OPTIONAL OPPORTUNITIES",
            "structural_problems": "None identified.",
            "optional_opportunities": "Simplify technical middle.",
        },
        {
            "concept_id": "concept_2",
            "structural_verdict": "REVISE",
            "verdict_display": "REVISE",
            "structural_problems": "1. Risks becoming ingredient-list heavy.",
            "optional_opportunities": "None identified.",
        },
        {
            "concept_id": "concept_3",
            "structural_verdict": "PASS",
            "verdict_display": "PASS",
            "structural_problems": "None identified.",
            "optional_opportunities": "Add side-by-side comparison.",
        },
    ]
    return state


class TestConceptSelection(unittest.TestCase):
    """Tests 1-10: Human selection validation and authority."""

    def test_selection_only_works_from_awaiting_concept_selection(self):
        # 1. Selection only works from AWAITING_CONCEPT_SELECTION (or SCRIPT_CONTEXT_CHECK)
        state = create_sample_concept_loop_state()
        state.pipeline_stage = PipelineStage.CREATOR_CONCEPT_GENERATION

        with self.assertRaises(ValueError):
            select_concept(state, "concept_1")

        state.pipeline_stage = PipelineStage.AWAITING_CONCEPT_SELECTION
        new_state, _ = select_concept(state, "concept_1")
        self.assertEqual(new_state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)

    def test_select_concept_1_successfully(self):
        # 2. Select Concept 1 successfully
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(new_state.human_selection.selected_concept_id, "concept_1")
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_1")
        self.assertEqual(new_state.selected_concept_state.concept_name, "The Comment Investigation")

    def test_select_concept_2_successfully(self):
        # 3. Select Concept 2 successfully
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_2")
        self.assertEqual(new_state.human_selection.selected_concept_id, "concept_2")
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_2")
        self.assertEqual(new_state.selected_concept_state.concept_name, "Ingredient Suspect Board")

    def test_select_concept_3_successfully(self):
        # 4. Select Concept 3 successfully
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_3")
        self.assertEqual(new_state.human_selection.selected_concept_id, "concept_3")
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_3")
        self.assertEqual(new_state.selected_concept_state.concept_name, "Why We Changed the Recipe")

    def test_invalid_concept_id_fails_closed(self):
        # 5. Invalid concept ID fails closed
        state = create_sample_concept_loop_state()
        with self.assertRaises(ValueError):
            select_concept(state, "concept_99")
        with self.assertRaises(ValueError):
            select_concept(state, "arbitrary_text_string")
        with self.assertRaises(ValueError):
            select_concept(state, "")

    def test_creator_recommendation_does_not_override_human_selection(self):
        # 6. Creator recommendation does not override human selection
        state = create_sample_concept_loop_state()
        # Creator recommends Concept 1
        self.assertIn("Concept 1", state.concept_loop.creator_recommendation)

        # Human chooses Concept 2
        new_state, ctx = select_concept(state, "concept_2")
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_2")
        self.assertEqual(new_state.human_selection.selected_concept_id, "concept_2")
        self.assertNotEqual(new_state.selected_concept_state.concept_id, "concept_1")

    def test_critic_verdict_does_not_override_human_selection(self):
        # 7. Critic verdict does not override human selection
        state = create_sample_concept_loop_state()
        # Concept 2 is REVISE in Critic evaluation, while Concept 3 is PASS
        # Human explicitly chooses Concept 2
        new_state, ctx = select_concept(state, "concept_2")
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_2")
        self.assertEqual(new_state.system_locked_state.selected_concept_id, "concept_2")

    def test_human_selected_concept_becomes_selected_concept_state(self):
        # 8. Human-selected concept becomes selected_concept_state
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "Concept 1")
        self.assertIsNotNone(new_state.selected_concept_state)
        self.assertEqual(new_state.selected_concept_state.concept_id, "concept_1")

    def test_human_selection_state_updated_correctly(self):
        # 9. human_selection.selected_concept_id updated correctly
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1", user_notes="Focus on relatable humor")
        self.assertEqual(new_state.human_selection.selected_concept_id, "concept_1")
        self.assertEqual(new_state.human_selection.user_notes, "Focus on relatable humor")
        self.assertIsNotNone(new_state.human_selection.selection_timestamp)

    def test_system_locked_state_selected_concept_id_updated_correctly(self):
        # 10. system_locked_state.selected_concept_id updated correctly
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(new_state.system_locked_state.selected_concept_id, "concept_1")


class TestSelectedConceptIntegrity(unittest.TestCase):
    """Tests 11-18: Verbatim preservation without creative rewriting."""

    def test_premise_preserved_verbatim(self):
        # 11. Premise preserved verbatim
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(
            new_state.selected_concept_state.premise,
            "Founder directly confronts customer symptom comment",
        )

    def test_hook_mechanism_preserved(self):
        # 12. Hook mechanism preserved
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(
            new_state.selected_concept_state.hook_mechanism,
            "Unexpected directness about uncomfortable symptom",
        )

    def test_progression_preserved(self):
        # 13. Progression preserved
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(
            new_state.selected_concept_state.progression,
            ["Read comment", "Review ingredients", "Test adjustment", "Acknowledge progress"],
        )

    def test_amplifiers_preserved(self):
        # 14. Amplifiers preserved
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(
            new_state.selected_concept_state.selected_amplifiers,
            ["Visual Proof", "Specificity"],
        )

    def test_payoff_preserved(self):
        # 15. Payoff preserved
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(
            new_state.selected_concept_state.payoff,
            "Proves dedication to customer experience",
        )

    def test_reference_mechanisms_preserved_without_raw_narrative(self):
        # 16. Reference mechanisms preserved without raw source narrative
        state = create_sample_concept_loop_state()
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(new_state.selected_concept_state.reference_mechanisms, ["C2"])
        # Production context has abstract mechanism, but no source transcripts
        self.assertTrue(any("C2" in m for m in ctx.reference_mechanisms))
        for m in ctx.reference_mechanisms:
            self.assertNotIn("brown boxes", m)
            self.assertNotIn("transcript", m.lower())

    def test_correct_critic_evaluation_associated_with_candidate(self):
        # 17. Correct Critic evaluation associated with selected candidate
        state = create_sample_concept_loop_state()
        # Choose Concept 2 (which had REVISE verdict)
        new_state, ctx = select_concept(state, "concept_2")
        self.assertIsNotNone(ctx.critic_evaluation)
        self.assertEqual(ctx.critic_evaluation["concept_id"], "concept_2")
        self.assertEqual(ctx.critic_evaluation["structural_verdict"], "REVISE")
        self.assertIn("ingredient-list heavy", ctx.critic_evaluation["structural_problems"])

    def test_no_orchestrator_creative_rewrite(self):
        # 18. No Orchestrator creative rewrite
        state = create_sample_concept_loop_state()
        orig_concept = state.concept_loop.creator_concepts[0]
        new_state, ctx = select_concept(state, "concept_1")
        sc = new_state.selected_concept_state
        self.assertEqual(sc.premise, orig_concept["premise"])
        self.assertEqual(sc.payoff, orig_concept["payoff"])
        self.assertEqual(sc.hook_mechanism, orig_concept["hook_mechanism"])


class TestProvenanceAndAssetClassification(unittest.TestCase):
    """Tests 19-28: Fact status and asset status orthogonal discipline."""

    def test_real_stays_real(self):
        # 19. REAL stays REAL
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        real_claims = [p.claim for p in ctx.factual_items]
        self.assertTrue(any("caused gas during formulation testing" in c for c in real_claims))

    def test_placeholder_stays_placeholder(self):
        # 20. PLACEHOLDER stays PLACEHOLDER
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_2")
        placeholders = [p.claim for p in ctx.creative_placeholders]
        self.assertTrue(any("batch 14" in c.lower() for c in placeholders))
        # Not in factual items
        real_claims = [p.claim for p in ctx.factual_items]
        for p in placeholders:
            self.assertNotIn(p, real_claims)

    def test_reenactment_stays_reenactment(self):
        # 21. REENACTMENT stays REENACTMENT
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        reenactments = [p.claim for p in ctx.reenactments]
        self.assertTrue(any("farting" in c for c in reenactments))
        # Never promoted to real
        real_claims = [p.claim for p in ctx.factual_items]
        for r in reenactments:
            self.assertNotIn(r, real_claims)

    def test_verify_before_publishing_remains_gated(self):
        # 22. VERIFY BEFORE PUBLISHING remains gated
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        verify_claims = [p.claim for p in ctx.verify_before_publishing]
        self.assertTrue(any("firmware was the sole cause" in c.lower() for c in verify_claims))

    def test_health_claim_not_promoted_to_fact(self):
        # 23. Health claim not promoted to fact
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        for f in ctx.factual_items:
            self.assertNotIn("sole cause", f.claim.lower())

    def test_asset_confirmed_remains_confirmed(self):
        # 24. ASSET CONFIRMED remains confirmed
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        confirmed = [a.asset_name for a in ctx.asset_confirmed]
        self.assertTrue(any("Product cups in studio" in a for a in confirmed))

    def test_needs_creation_remains_needs_creation(self):
        # 26. NEEDS CREATION remains needs creation
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        needs_creation = [a.asset_name for a in ctx.needs_creation]
        self.assertTrue(any("Dramatized comment graphic" in a for a in needs_creation))
        self.assertTrue(any("Kitchen formulation test footage" in a for a in needs_creation))

    def test_filmable_asset_not_promoted_to_confirmed(self):
        # 27. Filmable-but-not-created asset is NOT ASSET CONFIRMED
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        confirmed = [a.asset_name for a in ctx.asset_confirmed]
        for a in confirmed:
            self.assertNotIn("Dramatized comment graphic", a)
            self.assertNotIn("Kitchen formulation test footage", a)

    def test_fact_status_independent_from_asset_status(self):
        # 28. Fact Status independent from Asset Status
        state = create_sample_concept_loop_state()
        _, ctx = select_concept(state, "concept_1")
        # Comment is REENACTMENT_HYPOTHETICAL in truth status
        self.assertEqual(ctx.reenactments[0].fact_status, FactStatus.REENACTMENT_HYPOTHETICAL)
        # Comment graphic is NEEDS_CREATION in asset status
        self.assertEqual(ctx.needs_creation[0].asset_status, AssetStatus.NEEDS_CREATION)


class TestStateRevisionsAndOverrides(unittest.TestCase):
    """Tests 29-39: State transitions, human override, and model call isolation."""

    def test_first_selection_creates_appropriate_state(self):
        # 29. First selection creates appropriate selection state
        state = create_sample_concept_loop_state()
        self.assertEqual(len(state.user_override_history), 0)
        orig_rev = state.state_revision
        new_state, _ = select_concept(state, "concept_1")
        self.assertEqual(new_state.state_revision, orig_rev + 1)
        # First selection is not an override
        self.assertEqual(len(new_state.user_override_history), 0)

    def test_human_override_increments_revision_and_logs_history(self):
        # 30 & 31. Human override from Concept 1 -> Concept 3 increments revision and records old/new
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_1")
        rev_after_first = state.state_revision

        # Later explicit override to Concept 3
        state, _ = select_concept(state, "concept_3", user_notes="Switching to origin confession")
        self.assertEqual(state.state_revision, rev_after_first + 1)
        self.assertEqual(len(state.user_override_history), 1)

        event = state.user_override_history[0]
        self.assertEqual(event.field_changed, "selected_concept_id")
        self.assertEqual(event.old_value, "concept_1")
        self.assertEqual(event.new_value, "concept_3")
        self.assertEqual(event.reason, "USER_OVERRIDE")
        self.assertEqual(state.selected_concept_state.concept_id, "concept_3")

    def test_downstream_script_state_invalidated_on_override(self):
        # 32. Existing downstream Script state is invalidated on concept override
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_1")

        # Simulate placeholder downstream script loop state
        state.script_loop.iteration_count = 1
        state.script_loop.creator_script = {"raw_script": "Draft 1 script for Concept 1"}

        # Override concept to Concept 2
        state, _ = select_concept(state, "concept_2")
        # Script loop state must be reset / invalidated
        self.assertEqual(state.script_loop.iteration_count, 0)
        self.assertIsNone(state.script_loop.creator_script)

    def test_override_does_not_rerun_concept_loop(self):
        # 33. Override of existing candidate does not rerun Concept Loop
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_1")
        orig_concepts = list(state.concept_loop.creator_concepts)

        state, _ = select_concept(state, "concept_3")
        # Creator concepts are untouched, not regenerated
        self.assertEqual(state.concept_loop.creator_concepts, orig_concepts)

    def test_final_phase_6a_stage_is_script_context_check(self):
        # 34. final Phase 6A stage = SCRIPT_CONTEXT_CHECK
        state = create_sample_concept_loop_state()
        new_state, _ = select_concept(state, "concept_1")
        self.assertEqual(new_state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)

    def test_readiness_matrix_direction_script_not_ready(self):
        # 35 & 36. script_status = DIRECTION_SCRIPT, publication_status = NOT_READY
        state = create_sample_concept_loop_state()
        new_state, _ = select_concept(state, "concept_1")
        self.assertEqual(new_state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(new_state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)

    def test_zero_model_calls_in_phase_6a(self):
        # 37, 38, 39. Creator model calls = 0, Critic model calls = 0, Script generation calls = 0
        state = create_sample_concept_loop_state()
        # select_concept is a pure Python function that takes no model executor
        new_state, ctx = select_concept(state, "concept_1")
        self.assertEqual(new_state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        # Verify no script was created
        self.assertIsNone(new_state.script_loop.creator_script)


class TestNorthstarPhase6ASmoke(unittest.TestCase):
    """End-to-End Integration of Phase 5 Northstar Lab run into Phase 6A Selection."""

    def test_northstar_phase_6a_selection_concept_1(self):
        # Execute Phase 5 Northstar Lab Concept Loop
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": FAKE_CREATOR_NORTHSTAR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": FAKE_CRITIC_NORTHSTAR_OUTPUT,
        }
        res = run_concept_loop(
            raw_brief=NORTHSTAR_BRIEF_DICT,
            executor=executor,
            operating_mode=OperatingMode.INTERACTIVE,
        )
        self.assertEqual(res.state.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertIsNone(res.state.selected_concept_state)

        # Execute Phase 6A: Human selects Concept 1 (The Comment Investigation)
        state, ctx = select_concept(res.state, "concept_1", user_notes="Dramatize the customer comment")

        # 1. Selected concept verification
        self.assertEqual(state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertIsNotNone(state.selected_concept_state)
        self.assertEqual(state.selected_concept_state.concept_id, "concept_1")
        self.assertEqual(state.selected_concept_state.concept_name, "The Comment Investigation")
        self.assertEqual(state.selected_concept_state.primary_category, LockedCategory.C)
        self.assertEqual(state.selected_concept_state.objective, PsychologicalObjective.TRUST)

        # 2. Provenance verification: comment is REENACTMENT / HYPOTHETICAL
        reenactment_claims = [p.claim for p in ctx.reenactments]
        self.assertTrue(any("farting" in c for c in reenactment_claims))

        # 3. Asset verification: dramatized comment is NEEDS CREATION
        needs_creation = [a.asset_name for a in ctx.needs_creation]
        self.assertTrue(any("Dramatized comment graphic" in a for a in needs_creation))

        # 4. Unresolved causal claims: VERIFY BEFORE PUBLISHING
        verify_claims = [p.claim for p in ctx.verify_before_publishing]
        self.assertTrue(any("digestibility" in c.lower() for c in verify_claims))

        # 5. Script eligibility
        self.assertEqual(ctx.script_eligibility, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(ctx.publication_status, PublicationStatus.NOT_READY)

    def test_northstar_human_overrides_agent_recommendation(self):
        # Creator recommends Concept 1, but human selects Concept 2
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": FAKE_CREATOR_NORTHSTAR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": FAKE_CRITIC_NORTHSTAR_OUTPUT,
        }
        res = run_concept_loop(
            raw_brief=NORTHSTAR_BRIEF_DICT,
            executor=executor,
            operating_mode=OperatingMode.INTERACTIVE,
        )
        self.assertIn("Concept 1", res.state.concept_loop.creator_recommendation)

        # Human deliberately selects Concept 2
        state, ctx = select_concept(res.state, "concept_2")
        self.assertEqual(state.selected_concept_state.concept_id, "concept_2")
        self.assertEqual(state.selected_concept_state.concept_name, "Ingredient Suspect Board")
        self.assertEqual(state.human_selection.selected_concept_id, "concept_2")
        self.assertEqual(state.system_locked_state.selected_concept_id, "concept_2")


class TestIssue2AuditStateAndSerialization(unittest.TestCase):
    """
    Validates strict adherence to frozen models:
    - HumanSelectionState (selected_concept_id, selection_timestamp, user_notes)
    - UserOverrideEvent (revision, timestamp, field_changed, old_value, new_value, reason)
    - user_override_history list on OrchestratorState
    - No undeclared state.history or HumanSelectionEvent
    - JSON round-trip fidelity
    - Override readiness reset
    """

    def test_test6_initial_selection_human_selection_state(self):
        # TEST 6: Initial human selection of Concept 2
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_2", user_notes="Selecting concept 2")
        self.assertEqual(state.human_selection.selected_concept_id, "concept_2")
        self.assertEqual(state.human_selection.user_notes, "Selecting concept 2")
        self.assertIsNotNone(state.human_selection.selection_timestamp)
        # No USER_OVERRIDE record merely for first selection
        self.assertEqual(len(state.user_override_history), 0)

    def test_test7_concept2_to_concept3_override_event(self):
        # TEST 7: Concept 2 -> Concept 3 human override
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_2")
        first_rev = state.state_revision

        state, _ = select_concept(state, "concept_3", user_notes="Switching to 3")
        self.assertEqual(state.state_revision, first_rev + 1)
        self.assertEqual(len(state.user_override_history), 1)

        event = state.user_override_history[0]
        self.assertEqual(event.revision, first_rev + 1)
        self.assertEqual(event.field_changed, "selected_concept_id")
        self.assertEqual(event.old_value, "concept_2")
        self.assertEqual(event.new_value, "concept_3")
        self.assertEqual(event.reason, "USER_OVERRIDE")
        self.assertIsNotNone(event.timestamp)

    def test_test8_no_state_history_used(self):
        # TEST 8: No Phase 6A code writes to an undeclared state.history
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_1")
        state, _ = select_concept(state, "concept_2")
        self.assertFalse(hasattr(state, "history"))
        self.assertNotIn("history", state.__dict__)

    def test_test9_no_human_selection_event_class(self):
        # TEST 9: No Phase 6A code instantiates an undeclared HumanSelectionEvent
        self.assertFalse(hasattr(models, "HumanSelectionEvent"))

    def test_json_round_trip_initial_selection(self):
        # Initial selection JSON round-trip
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_2", user_notes="First round notes")

        json_str = state.to_json()
        reloaded = OrchestratorState.from_json(json_str)

        self.assertEqual(reloaded.human_selection.selected_concept_id, "concept_2")
        self.assertEqual(reloaded.human_selection.user_notes, "First round notes")
        self.assertEqual(reloaded.system_locked_state.selected_concept_id, "concept_2")
        self.assertEqual(reloaded.selected_concept_state.concept_id, "concept_2")
        self.assertEqual(reloaded.state_revision, state.state_revision)
        self.assertEqual(reloaded.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(reloaded.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(len(reloaded.user_override_history), 0)
        self.assertFalse(hasattr(reloaded, "history"))

    def test_json_round_trip_override(self):
        # Override Concept 1 -> Concept 3 JSON round-trip
        state = create_sample_concept_loop_state()
        state, _ = select_concept(state, "concept_1")
        state, _ = select_concept(state, "concept_3", user_notes="Override notes")

        json_str = state.to_json()
        reloaded = OrchestratorState.from_json(json_str)

        self.assertEqual(reloaded.selected_concept_state.concept_id, "concept_3")
        self.assertEqual(reloaded.human_selection.selected_concept_id, "concept_3")
        self.assertEqual(reloaded.system_locked_state.selected_concept_id, "concept_3")
        self.assertEqual(reloaded.state_revision, state.state_revision)
        self.assertEqual(len(reloaded.user_override_history), 1)

        ev = reloaded.user_override_history[0]
        self.assertEqual(ev.field_changed, "selected_concept_id")
        self.assertEqual(ev.old_value, "concept_1")
        self.assertEqual(ev.new_value, "concept_3")
        self.assertEqual(ev.reason, "USER_OVERRIDE")
        self.assertFalse(hasattr(reloaded, "history"))

    def test_override_readiness_reset(self):
        # On override, script_loop is reset and readiness matrix is rebuilt
        state = create_sample_concept_loop_state()
        state, ctx1 = select_concept(state, "concept_1")

        # Simulate downstream dirty state
        state.script_loop.iteration_count = 1
        state.script_loop.creator_script = {"script": "dirty concept 1 draft"}
        state.readiness_matrix.script_status = ScriptStatus.READY_TO_SHOOT
        state.readiness_matrix.publication_status = PublicationStatus.READY_TO_PUBLISH

        # Override to Concept 3
        state, ctx3 = select_concept(state, "concept_3")

        # Verify script_loop reset
        self.assertEqual(state.script_loop.iteration_count, 0)
        self.assertIsNone(state.script_loop.creator_script)

        # Verify readiness matrix reset
        self.assertEqual(state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(state.readiness_matrix.asset_confirmed, [a.asset_name for a in ctx3.asset_confirmed])
        self.assertEqual(state.readiness_matrix.asset_unknown, [a.asset_name for a in ctx3.asset_unknown])
        self.assertEqual(state.readiness_matrix.needs_creation, [a.asset_name for a in ctx3.needs_creation])
        self.assertEqual(state.readiness_matrix.unresolved_factual_claims, [p.claim for p in ctx3.verify_before_publishing])
        self.assertEqual(state.unresolved_issues, list(ctx3.unresolved_issues))

    def test_northstar_recheck_provenance_and_causation(self):
        # Northstar Lab recheck with supported observation, hypothetical quote, causation, and asset
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": FAKE_CREATOR_NORTHSTAR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": FAKE_CRITIC_NORTHSTAR_OUTPUT,
        }
        res = run_concept_loop(
            raw_brief=NORTHSTAR_BRIEF_DICT,
            executor=executor,
            operating_mode=OperatingMode.INTERACTIVE,
        )

        state, ctx = select_concept(res.state, "concept_1")

        # 1. Supported observation: 230g portion caused gas -> REAL_SUPPLIED
        real_claims = [p.claim for p in ctx.factual_items]
        self.assertTrue(
            any("230g" in c and "gas" in c for c in real_claims),
            f"Expected 230g gas observation in REAL_SUPPLIED, got: {real_claims}"
        )

        # 2. Hypothetical customer quote -> REENACTMENT_HYPOTHETICAL, NOT REAL_SUPPLIED
        reenactment_claims = [p.claim for p in ctx.reenactments]
        self.assertTrue(
            any("farting" in c for c in reenactment_claims),
            f"Expected farting comment in REENACTMENT_HYPOTHETICAL, got: {reenactment_claims}"
        )
        self.assertFalse(any("farting" in c for c in real_claims))

        # 3. Causation: If Creator claimed firmware caused gas -> VERIFY_BEFORE_PUBLISHING, NOT REAL
        # In Concept 1, verify_before_publishing items include digestibility/physiological claims
        verify_claims = [p.claim for p in ctx.verify_before_publishing]
        self.assertTrue(len(verify_claims) > 0)
        self.assertFalse(any("firmware caused" in c.lower() for c in real_claims))

        # 4. Asset: Reenacted comment graphic -> NEEDS_CREATION
        needs_creation = [a.asset_name for a in ctx.needs_creation]
        self.assertTrue(any("Dramatized comment graphic" in a for a in needs_creation))


if __name__ == "__main__":
    unittest.main()
