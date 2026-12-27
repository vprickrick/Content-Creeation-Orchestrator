"""
Unit tests for deterministic Placeholder Resolution and the READY_TO_SHOOT Gate (Phase 6B).
"""

from __future__ import annotations

import unittest

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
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
    evaluate_readiness_gate,
    resolve_placeholders,
)


class TestPlaceholderResolution(unittest.TestCase):
    def setUp(self):
        self.brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            locked_category=LockedCategory.C,
            locked_objective=PsychologicalObjective.TRUST,
            product_facts=[
                "Northstar Lab is high-protein, low-sugar.",
                "A roughly 230g portion caused gas for the founder/user during testing.",
            ],
            available_assets=["Product cups can be filmed."],
        )
        self.selected_concept = SelectedConceptState(
            concept_id="concept_1",
            concept_name="The Comment Investigation",
            primary_category=LockedCategory.C,
            objective=PsychologicalObjective.TRUST,
            premise="Founder investigates uncomfortable gas symptom",
            hook_mechanism="Reenacted customer symptom comment",
            progression=["Read comment", "Review ingredients", "Test adjustment", "Acknowledge progress"],
            selected_amplifiers=["Visual Proof", "Specificity"],
            payoff="Dedication to customer experience",
            brand_product_integration="Founder in kitchen with dessert cups",
            provenance=[
                ProvenanceItem(claim="A roughly 230g portion caused gas for the founder/user during testing.", fact_status=FactStatus.REAL_SUPPLIED),
                ProvenanceItem(claim='Reenacted comment: "I couldn\'t stop farting."', fact_status=FactStatus.REENACTMENT_HYPOTHETICAL),
                ProvenanceItem(claim="Firmware was the sole cause of gas.", fact_status=FactStatus.VERIFY_BEFORE_PUBLISHING),
            ],
            assets=[
                AssetItem(asset_name="Product cups can be filmed.", asset_status=AssetStatus.ASSET_CONFIRMED),
                AssetItem(asset_name="Dramatized comment graphic on screen", asset_status=AssetStatus.NEEDS_CREATION),
            ],
            placeholders=["14-day formulation adjustment cycle", "5g sensor gain benchmark"],
        )

    def test_verified_fact_matches_authoritative_brief(self):
        script_text = "During recipe testing, a roughly 230g portion caused gas."
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=self.selected_concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        self.assertIn("A roughly 230g portion caused gas for the founder/user during testing.", resolved_items)
        item = resolved_items["A roughly 230g portion caused gas for the founder/user during testing."]
        self.assertEqual(item.resolution_action, ResolutionAction.REPLACE_WITH_VERIFIED_DETAIL)
        self.assertTrue(item.is_resolved)
        self.assertEqual(item.final_status, FactStatus.REAL_SUPPLIED.value)

    def test_reenactment_clearly_framed_is_resolved(self):
        script_text = 'On screen super: "Reenacted customer comment." Founder speaks: "That comment isn\'t a real customer quote."'
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=self.selected_concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        comment_key = 'Reenacted comment: "I couldn\'t stop farting."'
        self.assertIn(comment_key, resolved_items)
        item = resolved_items[comment_key]
        self.assertEqual(item.resolution_action, ResolutionAction.FRAME_AS_REENACTMENT)
        self.assertTrue(item.is_resolved)
        self.assertEqual(item.final_status, FactStatus.REENACTMENT_HYPOTHETICAL.value)

    def test_unsupported_exact_number_remains_unresolved(self):
        script_text = "We tested 47 recipes to figure out what was happening."
        concept = SelectedConceptState(
            concept_id="concept_1",
            concept_name="Investigation",
            primary_category=LockedCategory.C,
            objective=PsychologicalObjective.TRUST,
            premise="Investigation",
            hook_mechanism="Hook",
            placeholders=["47 recipes"],
        )
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        self.assertIn("47 recipes", resolved_items)
        item = resolved_items["47 recipes"]
        self.assertEqual(item.resolution_action, ResolutionAction.UNRESOLVED)
        self.assertFalse(item.is_resolved)

    def test_unverified_causation_asserted_as_fact_remains_unresolved(self):
        script_text = "Firmware was the reason the camera caused gas."
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=self.selected_concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        self.assertIn("Firmware was the sole cause of gas.", resolved_items)
        item = resolved_items["Firmware was the sole cause of gas."]
        self.assertEqual(item.resolution_action, ResolutionAction.UNRESOLVED)
        self.assertFalse(item.is_resolved)

    def test_unverified_causation_reframed_as_hypothesis_is_resolved(self):
        script_text = "We investigated several ingredients as possible contributors, but we do not claim one cause was proven."
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=self.selected_concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        item = resolved_items["Firmware was the sole cause of gas."]
        self.assertEqual(item.resolution_action, ResolutionAction.REWRITE_TO_AVOID_EXACT_CLAIM)
        self.assertTrue(item.is_resolved)

    def test_removed_placeholder_is_resolved(self):
        # 14-day formulation adjustment cycle does not appear in script_text
        script_text = "We looked into the recipe without making assumptions."
        resolutions = resolve_placeholders(
            brief=self.brief,
            selected_concept=self.selected_concept,
            script_text=script_text,
        )
        resolved_items = {r.item: r for r in resolutions}
        self.assertIn("14-day formulation adjustment cycle", resolved_items)
        item = resolved_items["14-day formulation adjustment cycle"]
        self.assertEqual(item.resolution_action, ResolutionAction.REMOVE)
        self.assertTrue(item.is_resolved)

    def test_readiness_gate_passes_when_all_conditions_met(self):
        resolutions = [
            PlaceholderResolutionItem(
                item="portion caused gas",
                original_status="REAL_SUPPLIED",
                final_status="REAL_SUPPLIED",
                resolution_action=ResolutionAction.REPLACE_WITH_VERIFIED_DETAIL,
                is_resolved=True,
            ),
            PlaceholderResolutionItem(
                item="comment",
                original_status="REENACTMENT_HYPOTHETICAL",
                final_status="REENACTMENT_HYPOTHETICAL",
                resolution_action=ResolutionAction.FRAME_AS_REENACTMENT,
                is_resolved=True,
            ),
        ]
        asset_items = [
            AssetItem(asset_name="Product cups", asset_status=AssetStatus.ASSET_CONFIRMED),
            AssetItem(asset_name="Comment graphic", asset_status=AssetStatus.NEEDS_CREATION),
            AssetItem(asset_name="Founder talking head", asset_status=AssetStatus.NEEDS_CREATION),
        ]
        script_status, pub_status, blocking, matrix = evaluate_readiness_gate(
            critic_verdict="PASS WITH OPTIONAL OPPORTUNITIES",
            critic_structural_issues=[],
            concept_integrity_intact=True,
            resolutions=resolutions,
            provenance_items=[ProvenanceItem(claim="portion caused gas", fact_status=FactStatus.REAL_SUPPLIED)],
            asset_items=asset_items,
            unresolved_issues=[],
            script_text="Script discussing verified facts with dramatized comment.",
            brief=self.brief,
        )
        self.assertEqual(script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(pub_status, PublicationStatus.NOT_READY)
        self.assertEqual(len(blocking), 0)
        self.assertEqual(matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(matrix.publication_status, PublicationStatus.NOT_READY)

    def test_readiness_gate_blocked_by_critic_verdict(self):
        script_status, pub_status, blocking, matrix = evaluate_readiness_gate(
            critic_verdict="REVISE",
            critic_structural_issues=["Pacing slows drastically in the middle."],
            concept_integrity_intact=True,
            resolutions=[],
            provenance_items=[],
            asset_items=[],
            unresolved_issues=[],
            script_text="Some script",
            brief=self.brief,
        )
        self.assertEqual(script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(pub_status, PublicationStatus.NOT_READY)
        self.assertTrue(any("CRITIC_VERDICT_BLOCKING" in b for b in blocking))

    def test_readiness_gate_blocked_by_unresolved_claim_in_copy(self):
        resolutions = [
            PlaceholderResolutionItem(
                item="tested 47 batches",
                original_status="CREATIVE_PLACEHOLDER",
                final_status="VERIFY_BEFORE_PUBLISHING",
                resolution_action=ResolutionAction.UNRESOLVED,
                is_resolved=False,
            )
        ]
        script_status, pub_status, blocking, matrix = evaluate_readiness_gate(
            critic_verdict="PASS",
            critic_structural_issues=[],
            concept_integrity_intact=True,
            resolutions=resolutions,
            provenance_items=[],
            asset_items=[],
            unresolved_issues=[],
            script_text="In our kitchen we tested 47 batches before launching.",
            brief=self.brief,
        )
        self.assertEqual(script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertTrue(any("tested 47 batches" in b for b in blocking))

    def test_readiness_gate_blocked_by_unverified_causation_in_copy(self):
        provenance_items = [
            ProvenanceItem(claim="Firmware was the reason the camera caused gas.", fact_status=FactStatus.VERIFY_BEFORE_PUBLISHING)
        ]
        script_status, pub_status, blocking, matrix = evaluate_readiness_gate(
            critic_verdict="PASS",
            critic_structural_issues=[],
            concept_integrity_intact=True,
            resolutions=[],
            provenance_items=provenance_items,
            asset_items=[],
            unresolved_issues=[],
            script_text="Firmware was the reason the camera caused gas.",
            brief=self.brief,
        )
        self.assertEqual(script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertTrue(any("Firmware was the reason" in b for b in blocking))

    def test_readiness_gate_allows_needs_creation_assets(self):
        asset_items = [
            AssetItem(asset_name="Kitchen test b-roll", asset_status=AssetStatus.NEEDS_CREATION),
            AssetItem(asset_name="High-speed macro footage", asset_status=AssetStatus.NEEDS_CREATION),
        ]
        script_status, pub_status, blocking, matrix = evaluate_readiness_gate(
            critic_verdict="PASS",
            critic_structural_issues=[],
            concept_integrity_intact=True,
            resolutions=[],
            provenance_items=[],
            asset_items=asset_items,
            unresolved_issues=[],
            script_text="Clean script text without unverified claims.",
            brief=self.brief,
        )
        self.assertEqual(script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(len(blocking), 0)


if __name__ == "__main__":
    unittest.main()
