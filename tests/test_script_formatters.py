"""
Unit tests for Final Script Package Formatter in Phase 6B.
"""

from __future__ import annotations

import unittest

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    FactStatus,
    LockedCategory,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    ScriptStatus,
    SelectedConceptState,
)
from orchestrator.placeholder_resolution import (
    PlaceholderResolutionItem,
    ResolutionAction,
)
from orchestrator.script_formatters import format_final_script_package


class TestScriptFormatters(unittest.TestCase):
    def setUp(self):
        self.selected_concept = SelectedConceptState(
            concept_id="concept_1",
            concept_name="The Comment Investigation",
            primary_category=LockedCategory.C,
            objective=PsychologicalObjective.TRUST,
            premise="Founder investigates uncomfortable gas symptom",
            hook_mechanism="Reenacted customer symptom comment",
            progression=["Read comment", "Review ingredients", "Test adjustment", "Acknowledge progress"],
            selected_amplifiers=["Visual Proof", "Specificity"],
            payoff="Trust through transparency",
            brand_product_integration="Founder in kitchen with dessert cups",
        )
        self.final_script = {
            "concept_id": "concept_1",
            "hook": "On-screen super: 'I tried your camera and could not stop farting.'",
            "spoken_dialogue": "Founder: 'That comment isn't a real customer quote, but the symptom was real for me.'",
            "on_screen_text": "SUPER: REENACTED COMMENT\nSUPER: TESTING DIARY",
            "visual_actions": "Founder sits at kitchen counter with recipe logs and dessert cups.",
            "editing_notes": "Fast cut on beat 2; hold shot on beat 4.",
            "progression": [
                "Beat 1: Read comment and clarify context",
                "Beat 2: Show recipe logs and ingredient breakdown",
                "Beat 3: Explain investigation into firmware and sensor gain",
                "Beat 4: State transparent commitment to digestion testing",
            ],
            "payoff": "We investigate the eating experience instead of pretending the problem does not exist.",
            "cta": "None",
        }
        self.critic_evaluation = {
            "structural_verdict": "PASS_WITH_OPTIONAL_OPPORTUNITIES",
            "verdict_display": "PASS WITH OPTIONAL OPPORTUNITIES",
            "structural_problems": "Pacing slows slightly in beat 3 when listing ingredients.",
            "optional_opportunities": "Simplify ingredient list to focus primarily on fiber types.",
        }
        self.provenance_items = [
            ProvenanceItem(claim="230g portion caused gas during testing", fact_status=FactStatus.REAL_SUPPLIED),
            ProvenanceItem(claim="Customer comment quote", fact_status=FactStatus.REENACTMENT_HYPOTHETICAL),
        ]
        self.asset_items = [
            AssetItem(asset_name="Product cups in studio", asset_status=AssetStatus.ASSET_CONFIRMED),
            AssetItem(asset_name="Comment graphic overlay", asset_status=AssetStatus.NEEDS_CREATION),
        ]
        self.resolutions = [
            PlaceholderResolutionItem(
                item="230g portion caused gas during testing",
                original_status="REAL_SUPPLIED",
                final_status="REAL_SUPPLIED",
                resolution_action=ResolutionAction.REPLACE_WITH_VERIFIED_DETAIL,
                remaining_requirement="",
                is_resolved=True,
            ),
            PlaceholderResolutionItem(
                item="Customer comment quote",
                original_status="REENACTMENT_HYPOTHETICAL",
                final_status="REENACTMENT_HYPOTHETICAL",
                resolution_action=ResolutionAction.FRAME_AS_REENACTMENT,
                remaining_requirement="Maintain on-screen dramatization super",
                is_resolved=True,
            ),
        ]

    def test_formatter_includes_all_seven_sections(self):
        package = format_final_script_package(
            selected_concept=self.selected_concept,
            final_script=self.final_script,
            critic_evaluation=self.critic_evaluation,
            provenance_items=self.provenance_items,
            asset_items=self.asset_items,
            placeholder_resolutions=self.resolutions,
            script_status=ScriptStatus.READY_TO_SHOOT,
            publication_status=PublicationStatus.NOT_READY,
        )
        self.assertIn("# FINAL SCRIPT PACKAGE", package)
        self.assertIn("## 1. SELECTED CONCEPT FOUNDATION", package)
        self.assertIn("## 2. FINAL SCRIPT", package)
        self.assertIn("## 3. CRITIC EVALUATION RESULT", package)
        self.assertIn("## 4. PROVENANCE & FACTUAL VERIFICATION", package)
        self.assertIn("## 5. PRODUCTION ASSET PLAN", package)
        self.assertIn("## 6. PLACEHOLDER RESOLUTION PASS", package)
        self.assertIn("## 7. READINESS MATRIX", package)

    def test_formatter_never_displays_ready_to_publish(self):
        package = format_final_script_package(
            selected_concept=self.selected_concept,
            final_script=self.final_script,
            critic_evaluation=self.critic_evaluation,
            provenance_items=self.provenance_items,
            asset_items=self.asset_items,
            placeholder_resolutions=self.resolutions,
            script_status=ScriptStatus.READY_TO_SHOOT,
            publication_status=PublicationStatus.NOT_READY,
        )
        self.assertNotIn("READY_TO_PUBLISH", package)
        self.assertIn("NOT_READY", package)

    def test_formatter_preserves_dialogue_verbatim(self):
        package = format_final_script_package(
            selected_concept=self.selected_concept,
            final_script=self.final_script,
            critic_evaluation=self.critic_evaluation,
            provenance_items=self.provenance_items,
            asset_items=self.asset_items,
            placeholder_resolutions=self.resolutions,
            script_status=ScriptStatus.READY_TO_SHOOT,
            publication_status=PublicationStatus.NOT_READY,
        )
        self.assertIn("Founder: 'That comment isn't a real customer quote, but the symptom was real for me.'", package)
        self.assertIn("SUPER: REENACTED COMMENT", package)

    def test_formatter_displays_blocking_conditions(self):
        blocking = [
            "UNVERIFIED_CLAIM_IN_COPY: 'Firmware caused gas' asserted without proof.",
            "CRITIC_VERDICT_BLOCKING: Final Critic structural verdict was 'REVISE'.",
        ]
        package = format_final_script_package(
            selected_concept=self.selected_concept,
            final_script=self.final_script,
            critic_evaluation=self.critic_evaluation,
            provenance_items=self.provenance_items,
            asset_items=self.asset_items,
            placeholder_resolutions=self.resolutions,
            script_status=ScriptStatus.DIRECTION_SCRIPT,
            publication_status=PublicationStatus.NOT_READY,
            blocking_reasons=blocking,
        )
        self.assertIn("DIRECTION_SCRIPT", package)
        self.assertIn("UNVERIFIED_CLAIM_IN_COPY", package)
        self.assertIn("CRITIC_VERDICT_BLOCKING", package)


if __name__ == "__main__":
    unittest.main()
