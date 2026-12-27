"""
Unit tests for deterministic formatters in Loop A (Concept Development).
"""

import unittest

from orchestrator.formatters import (
    format_category_routing_package,
    format_concept_decision_package,
)
from orchestrator.models import (
    ContentBrief,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    PsychologicalObjective,
    RequestedCategory,
    RetrievedReference,
    SystemLockedState,
)


class TestConceptFormatter(unittest.TestCase):
    def setUp(self):
        self.brief = ContentBrief(
            brand="ChronoTech",
            product="AeroWatch",
            business_goal="Launch new titanium smartwatch",
            requested_category=RequestedCategory.A,
            locked_category=LockedCategory.A,
            locked_objective=PsychologicalObjective.ATTENTION,
            product_facts=["Grade 5 titanium chassis", "Sub-40 gram weight"],
            available_assets=["Watch 3D renders"],
        )
        self.state = OrchestratorState(
            session_id="test_session_1234",
            content_brief=self.brief,
            operating_mode=OperatingMode.INTERACTIVE,
            pipeline_stage=PipelineStage.AWAITING_CONCEPT_SELECTION,
            system_locked_state=SystemLockedState(
                brand="ChronoTech",
                product="AeroWatch",
                locked_category=LockedCategory.A,
                locked_objective=PsychologicalObjective.ATTENTION,
            ),
        )
        self.concepts = [
            {
                "concept_id": "concept_1",
                "concept_name": "The Weightless Drop",
                "primary_category": "Category A",
                "objective": "Attention",
                "premise": "A feather and a watch falling in slow motion",
                "hook_mechanism": "Unexpected kinetic parity",
                "amplifiers": "Visual Proof, Incongruence",
                "payoff": "Both land at the exact same millisecond",
                "assets": "NEEDS CREATION (feather and vacuum chamber)",
                "provenance_notes": "REAL_SUPPLIED: 40 gram weight",
            },
            {
                "concept_id": "concept_2",
                "concept_name": "The Heavy Box",
                "primary_category": "Category A",
                "objective": "Attention",
                "premise": "Courier struggles with an oversized metal crate",
                "hook_mechanism": "Stakes and physical struggle mismatch",
                "amplifiers": "Mismatch, Uncertainty",
                "payoff": "Opens box to find featherweight watch",
                "assets": "NEEDS CREATION (actor, shipping crate)",
                "provenance_notes": "CREATIVE PLACEHOLDER: 50kg crate weight",
            },
            {
                "concept_id": "concept_3",
                "concept_name": "The Balloon Flight",
                "primary_category": "Category A",
                "objective": "Attention",
                "premise": "Single party balloon carries the watch away",
                "hook_mechanism": "Visual impossibility curiosity",
                "amplifiers": "Novel Angle",
                "payoff": "Watch floats up to the sky",
                "assets": "NEEDS CREATION (helium balloon, watch rig)",
                "provenance_notes": "VERIFY BEFORE PUBLISHING: Helium lift capacity",
            },
        ]
        self.evaluations = [
            {
                "concept_id": "concept_1",
                "structural_verdict": "PASS",
                "verdict_display": "PASS",
                "structural_problems": "None identified.",
                "optional_opportunities": "Enhance sound design at impact.",
            },
            {
                "concept_id": "concept_2",
                "structural_verdict": "PASS",
                "verdict_display": "PASS WITH OPTIONAL OPPORTUNITIES",
                "structural_problems": "None identified.",
                "optional_opportunities": "Shorten crate opening beat.",
            },
            {
                "concept_id": "concept_3",
                "structural_verdict": "FAIL",
                "verdict_display": "FAIL",
                "structural_problems": "1. Physics violation without comedic context.\n2. Asset risk.",
                "optional_opportunities": "None identified.",
            },
        ]

    def test_format_category_routing_package_unresolved(self):
        pkg = format_category_routing_package(
            scores={"A": 1, "B": 1, "C": 0},
            matched_signals={"A": ["viral"], "B": ["story"], "C": []},
            reason="Tie between Category A and Category B.",
            operating_mode=OperatingMode.INTERACTIVE,
        )
        self.assertIn("# CATEGORY ROUTING CHECKPOINT", pkg)
        self.assertIn("Score 1", pkg)
        self.assertIn("viral", pkg)
        self.assertIn("story", pkg)
        self.assertIn("HUMAN ACTION REQUIRED", pkg)
        # Asserts no winner invented
        self.assertNotIn("System Recommended Category:", pkg)

    def test_format_concept_decision_package_contains_all_three_candidates(self):
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
            creator_recommendation="concept_1",
        )
        self.assertIn("The Weightless Drop", pkg)
        self.assertIn("The Heavy Box", pkg)
        self.assertIn("The Balloon Flight", pkg)
        self.assertIn("concept_1", pkg)
        self.assertIn("concept_2", pkg)
        self.assertIn("concept_3", pkg)

    def test_creator_recommendation_and_critic_evaluation_separated(self):
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
            creator_recommendation="Concept 1",
        )
        self.assertIn("## 1. CREATOR RECOMMENDATION", pkg)
        self.assertIn("Concept 1", pkg)
        self.assertIn("## 2. CRITIC INDEPENDENT EVALUATION SUMMARY", pkg)
        self.assertIn("- **CONCEPT_1:** PASS", pkg)
        self.assertIn("- **CONCEPT_2:** PASS WITH OPTIONAL OPPORTUNITIES", pkg)
        self.assertIn("- **CONCEPT_3:** FAIL", pkg)
        # NEVER merges into "System Recommendation"
        self.assertNotIn("System Recommendation", pkg)
        self.assertNotIn("Winning Concept:", pkg)

    def test_epistemic_provenance_and_assets_strictly_separated(self):
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
        )
        self.assertIn("#### Epistemic Provenance (Truth Status)", pkg)
        self.assertIn("#### Production Asset Inventory", pkg)
        self.assertIn("REAL_SUPPLIED: 40 gram weight", pkg)
        self.assertIn("NEEDS CREATION (feather and vacuum chamber)", pkg)

    def test_references_formatted_as_mechanism_only(self):
        refs = [
            RetrievedReference(
                reference_id="A1",
                authoritative_abstract_mechanism="Establish high expectation then violate kinetic trajectory.",
                forbidden_surface_elements=["Monster Energy can", "fishing boat", "bass jumping"],
            )
        ]
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
            references=refs,
        )
        self.assertIn("REFERENCE MECHANISMS UTILIZED (MECHANISM-ONLY)", pkg)
        self.assertIn("A1", pkg)
        self.assertIn("Establish high expectation then violate kinetic trajectory.", pkg)
        self.assertIn("Monster Energy can", pkg)
        # No transcript anchors or video transcripts
        self.assertNotIn("transcript", pkg.lower())

    def test_creator_critic_disagreements_preserved(self):
        disagreements = [
            {
                "concept_id": "revised",
                "disposition": "REJECT",
                "rationale": "Critic suggested removing the feather, but the feather is essential to the kinetic contrast.",
            }
        ]
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
            disagreements=disagreements,
        )
        self.assertIn("CREATOR / CRITIC DISAGREEMENTS", pkg)
        self.assertIn("REJECT", pkg)
        self.assertIn("feather is essential", pkg)

    def test_no_invented_strengths_or_tradeoffs(self):
        pkg = format_concept_decision_package(
            state=self.state,
            concepts=self.concepts,
            evaluations=self.evaluations,
        )
        self.assertNotIn("Best for virality", pkg)
        self.assertNotIn("Highest conversion potential", pkg)


if __name__ == "__main__":
    unittest.main()
