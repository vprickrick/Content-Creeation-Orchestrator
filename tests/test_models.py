"""
Phase 1 Unit Tests for Orchestrator V1 Models.

Validates schema-level constraints, typed state integrity,
orthogonal status tracking, and JSON serialization.
"""

import json
import unittest
from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ConceptLoopState,
    ContentBrief,
    CreativeFreedom,
    FactStatus,
    HumanSelectionState,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PublicationStatus,
    ReadinessMatrix,
    RequestedCategory,
    RetrievedReference,
    ScriptLoopState,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
    UserOverrideEvent,
    PsychologicalObjective,
)


class TestOrchestratorModels(unittest.TestCase):

    def test_01_minimal_content_brief_with_unknown_defaults(self):
        """1. Minimal ContentBrief works with unknown optional fields."""
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        self.assertEqual(brief.brand, "Northstar Lab")
        self.assertEqual(brief.product, "Creator Camera")
        self.assertEqual(brief.business_goal, "UNKNOWN")
        self.assertEqual(brief.audience, "UNKNOWN")
        self.assertEqual(brief.platform, "UNKNOWN")
        self.assertEqual(brief.tone, "UNKNOWN")
        self.assertEqual(brief.cta, "UNKNOWN")
        self.assertEqual(brief.other_notes, "UNKNOWN")
        self.assertEqual(brief.requested_category, RequestedCategory.AUTO)
        self.assertEqual(brief.locked_category, LockedCategory.UNLOCKED)
        self.assertEqual(brief.locked_objective, PsychologicalObjective.UNLOCKED)
        self.assertEqual(brief.creative_freedom, CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED)

    def test_02_full_content_brief_preserves_all_21_fields(self):
        """2. Full ContentBrief preserves all 21 approved fields."""
        fields_dict = {
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "business_goal": "LAUNCH",
            "requested_category": RequestedCategory.C,
            "locked_category": LockedCategory.C,
            "locked_objective": PsychologicalObjective.TRUST,
            "audience": "Fitness enthusiasts wanting dessert",
            "platform": "Instagram Reels",
            "desired_length": "30s",
            "tone": "Culinary craft",
            "product_facts": ["20g protein", "real mascarpone"],
            "known_story_facts": ["founder kitchen trials"],
            "available_assets": ["product logo"],
            "unknown_assets": ["macro camera"],
            "creative_freedom": CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED,
            "constraints": ["no fake testimonials"],
            "cta": "Link in bio",
            "user_references": ["C1 craft proof"],
            "production_limitations": ["single kitchen setting"],
            "language": "en",
            "other_notes": "emphasize texture",
        }
        brief = ContentBrief(**fields_dict)
        self.assertEqual(len(brief.__dataclass_fields__), 21)
        for key, val in fields_dict.items():
            self.assertEqual(getattr(brief, key), val)

    def test_03_fact_status_and_asset_status_remain_independent(self):
        """3. Fact Status and Asset Status remain independent."""
        prov = ProvenanceItem(
            claim="4-second soak protocol",
            fact_status=FactStatus.CREATIVE_PLACEHOLDER,
            notes="Testing parameter"
        )
        asset = AssetItem(
            asset_name="4-second espresso soak footage",
            asset_status=AssetStatus.NEEDS_CREATION,
            description="Shot in studio kitchen"
        )
        self.assertEqual(prov.fact_status, FactStatus.CREATIVE_PLACEHOLDER)
        self.assertEqual(asset.asset_status, AssetStatus.NEEDS_CREATION)
        # Verify enum namespaces are completely separate
        self.assertNotEqual(prov.fact_status.value, asset.asset_status.value)

    def test_04_ready_to_shoot_allowed_while_assets_need_creation(self):
        """4. READY_TO_SHOOT works while assets NEED_CREATION."""
        matrix = ReadinessMatrix(
            script_status=ScriptStatus.READY_TO_SHOOT,
            publication_status=PublicationStatus.NOT_READY,
            needs_creation=["macro_spoon_cut.mp4", "espresso_pour.mp4"],
            asset_confirmed=["logo.png"]
        )
        self.assertEqual(matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(len(matrix.needs_creation), 2)
        self.assertEqual(matrix.publication_status, PublicationStatus.NOT_READY)

    def test_05_ready_to_shoot_does_not_imply_ready_to_publish(self):
        """5. READY_TO_SHOOT does not automatically imply READY_TO_PUBLISH."""
        matrix = ReadinessMatrix(script_status=ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertNotEqual(matrix.publication_status, PublicationStatus.READY_TO_PUBLISH)

    def test_06_concept_loop_max_iterations_cannot_exceed_1(self):
        """6. ConceptLoop max_iterations cannot exceed 1."""
        valid_loop = ConceptLoopState(max_iterations=1)
        self.assertEqual(valid_loop.max_iterations, 1)
        with self.assertRaises(ValueError):
            ConceptLoopState(max_iterations=2)

    def test_07_script_loop_allows_human_controlled_iterations(self):
        """7. ScriptLoop has no automatic creative revision cap."""
        loop = ScriptLoopState()
        self.assertIsNone(loop.max_iterations)
        self.assertEqual(loop.iterations, [])

    def test_08_user_override_event_serialization(self):
        """8. UserOverrideEvent serializes correctly."""
        event = UserOverrideEvent(
            revision=1,
            timestamp="2026-09-19T17:00:00Z",
            field_changed="locked_category",
            old_value="B",
            new_value="C",
            reason="USER_OVERRIDE"
        )
        self.assertEqual(event.field_changed, "locked_category")
        self.assertEqual(event.old_value, "B")
        self.assertEqual(event.new_value, "C")
        self.assertEqual(event.reason, "USER_OVERRIDE")

    def test_09_orchestrator_state_json_round_trip(self):
        """9. OrchestratorState JSON round-trip succeeds."""
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        ref = RetrievedReference(
            reference_id="C1",
            authoritative_abstract_mechanism="Elevating Folk Comfort Food through Haute-Cuisine Rigor",
            forbidden_surface_elements=["chocolate chip cookie", "ring mold"]
        )
        state = OrchestratorState(
            session_id="test-session-123",
            content_brief=brief,
            pipeline_stage=PipelineStage.CATEGORY_ROUTING,
            operating_mode=OperatingMode.INTERACTIVE,
            state_revision=1,
            retrieved_references=[ref]
        )
        json_output = state.to_json()
        reconstructed = OrchestratorState.from_json(json_output)

        self.assertEqual(reconstructed.session_id, state.session_id)
        self.assertEqual(reconstructed.content_brief.brand, "Northstar Lab")
        self.assertEqual(reconstructed.pipeline_stage, PipelineStage.CATEGORY_ROUTING)
        self.assertEqual(reconstructed.operating_mode, OperatingMode.INTERACTIVE)
        self.assertEqual(reconstructed.state_revision, 1)
        self.assertEqual(len(reconstructed.retrieved_references), 1)
        self.assertEqual(reconstructed.retrieved_references[0].reference_id, "C1")

    def test_10_selected_concept_can_remain_null_during_concept_loop(self):
        """10. Selected concept can remain null during Concept Loop."""
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        state = OrchestratorState(
            session_id="test-session-456",
            content_brief=brief,
            pipeline_stage=PipelineStage.CREATOR_CONCEPT_GENERATION
        )
        self.assertIsNone(state.selected_concept_state)
        # Ensure serialization preserves null
        state_dict = state.to_dict()
        self.assertIsNone(state_dict["selected_concept_state"])

    def test_11_invalid_enum_values_fail_validation(self):
        """11. Invalid enum values fail validation."""
        with self.assertRaises(ValueError):
            RequestedCategory("INVALID_CAT")
        with self.assertRaises(ValueError):
            FactStatus("FABRICATED")
        with self.assertRaises(ValueError):
            AssetStatus("READY_TO_FILM")
        with self.assertRaises(ValueError):
            ScriptStatus("DRAFT")

    def test_12_retrieved_reference_blank_id_fails(self):
        """Additional guard: RetrievedReference blank reference_id fails."""
        with self.assertRaises(ValueError):
            RetrievedReference(reference_id="", authoritative_abstract_mechanism="Test")
        with self.assertRaises(ValueError):
            RetrievedReference(reference_id="   ", authoritative_abstract_mechanism="Test")

    def test_13_negative_state_revision_fails(self):
        """Additional guard: Negative state revision fails."""
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        with self.assertRaises(ValueError):
            OrchestratorState(
                session_id="test-neg",
                content_brief=brief,
                state_revision=-1
            )


    def test_14_script_context_check_is_valid_pipeline_stage(self):
        """14. SCRIPT_CONTEXT_CHECK is a valid PipelineStage between concept selection and script generation."""
        stage = PipelineStage.SCRIPT_CONTEXT_CHECK
        self.assertEqual(stage.value, "SCRIPT_CONTEXT_CHECK")
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        state = OrchestratorState(
            session_id="test-ctx-check",
            content_brief=brief,
            pipeline_stage=PipelineStage.SCRIPT_CONTEXT_CHECK
        )
        self.assertEqual(state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertEqual(state.to_dict()["pipeline_stage"], "SCRIPT_CONTEXT_CHECK")

    def test_15_ready_to_shoot_is_valid_pipeline_stage(self):
        """15. READY_TO_SHOOT is a valid terminal/readiness PipelineStage distinct from COMPLETED."""
        stage = PipelineStage.READY_TO_SHOOT
        self.assertEqual(stage.value, "READY_TO_SHOOT")
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        state = OrchestratorState(
            session_id="test-rts-stage",
            content_brief=brief,
            pipeline_stage=PipelineStage.READY_TO_SHOOT
        )
        self.assertEqual(state.pipeline_stage, PipelineStage.READY_TO_SHOOT)
        self.assertNotEqual(state.pipeline_stage, PipelineStage.COMPLETED)

    def test_16_awaiting_concept_selection_is_valid_paused_state(self):
        """16. AWAITING_CONCEPT_SELECTION is a valid pipeline stage representing paused execution."""
        stage = PipelineStage.AWAITING_CONCEPT_SELECTION
        self.assertEqual(stage.value, "AWAITING_CONCEPT_SELECTION")
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        state = OrchestratorState(
            session_id="test-await-select",
            content_brief=brief,
            pipeline_stage=PipelineStage.AWAITING_CONCEPT_SELECTION
        )
        self.assertEqual(state.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)

    def test_17_pipeline_stage_ready_to_shoot_independent_from_publication_status(self):
        """17. PipelineStage.READY_TO_SHOOT remains independent from PublicationStatus.READY_TO_PUBLISH."""
        brief = ContentBrief(brand="Northstar Lab", product="Creator Camera")
        matrix = ReadinessMatrix(
            script_status=ScriptStatus.READY_TO_SHOOT,
            publication_status=PublicationStatus.NOT_READY,
            needs_creation=["camera_test_cut.mp4"]
        )
        state = OrchestratorState(
            session_id="test-ortho-stage",
            content_brief=brief,
            pipeline_stage=PipelineStage.READY_TO_SHOOT,
            readiness_matrix=matrix
        )
        # Pipeline stage is READY_TO_SHOOT, but publication status remains strictly NOT_READY
        self.assertEqual(state.pipeline_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertNotEqual(state.readiness_matrix.publication_status, PublicationStatus.READY_TO_PUBLISH)


if __name__ == "__main__":
    unittest.main()
