"""
Unit tests for Production Context building, provenance classification,
and asset classification in Phase 6A.
"""

from __future__ import annotations

import unittest

from orchestrator.models import (
    AssetStatus,
    ContentBrief,
    FactStatus,
    LockedCategory,
    PsychologicalObjective,
    PublicationStatus,
    RetrievedReference,
    ScriptStatus,
)
from orchestrator.production_context import (
    build_production_context,
    parse_asset_inventory,
    parse_provenance_notes,
)


class TestProductionContext(unittest.TestCase):
    def setUp(self):
        self.brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            locked_category=LockedCategory.C,
            locked_objective=PsychologicalObjective.TRUST,
            product_facts=["Northstar Lab is high-protein, low-sugar.", "Portion caused gas during testing."],
            available_assets=["Product cups can be filmed."],
            unknown_assets=["Footage of gas reaction."],
        )
        self.raw_prov = """# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Northstar Lab is high-protein, low-sugar.
- Portion caused gas during testing.
CREATIVE PLACEHOLDERS:
- 14-day formulation adjustment cycle.
- 5g sensor gain benchmark.
REENACTMENTS / HYPOTHETICALS:
- Reenacted customer comment: "I tried your camera and couldn't stop farting."
- Dramatized detective inspection scene.
VERIFY BEFORE PUBLISHING:
- Firmware is the primary gas contributor.
- Blood glucose spike response is under 10%.
"""
        self.raw_assets = """Required Assets:
- ASSET CONFIRMED: Product cups on kitchen bench
- ASSET UNKNOWN: Warehouse ingredient bins
- NEEDS CREATION: Dramatized comment graphic on screen
- NEEDS CREATION: High-speed thermal camera footage
"""

    def test_parse_provenance_notes_preserves_four_categories(self):
        prov = parse_provenance_notes(self.raw_prov, brief=self.brief)
        self.assertEqual(len(prov["REAL_SUPPLIED"]), 2)
        self.assertEqual(len(prov["CREATIVE_PLACEHOLDER"]), 2)
        self.assertEqual(len(prov["REENACTMENT_HYPOTHETICAL"]), 2)
        self.assertEqual(len(prov["VERIFY_BEFORE_PUBLISHING"]), 2)

        self.assertEqual(prov["REAL_SUPPLIED"][0].fact_status, FactStatus.REAL_SUPPLIED)
        self.assertEqual(prov["CREATIVE_PLACEHOLDER"][0].fact_status, FactStatus.CREATIVE_PLACEHOLDER)
        self.assertEqual(prov["REENACTMENT_HYPOTHETICAL"][0].fact_status, FactStatus.REENACTMENT_HYPOTHETICAL)
        self.assertEqual(prov["VERIFY_BEFORE_PUBLISHING"][0].fact_status, FactStatus.VERIFY_BEFORE_PUBLISHING)

    def test_no_automatic_promotion_placeholder_to_real(self):
        prov = parse_provenance_notes(self.raw_prov, brief=self.brief)
        placeholder_claims = [p.claim for p in prov["CREATIVE_PLACEHOLDER"]]
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        for claim in placeholder_claims:
            self.assertNotIn(claim, real_claims)

    def test_no_automatic_promotion_reenactment_to_real(self):
        prov = parse_provenance_notes(self.raw_prov, brief=self.brief)
        reenactment_claims = [p.claim for p in prov["REENACTMENT_HYPOTHETICAL"]]
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        for claim in reenactment_claims:
            self.assertNotIn(claim, real_claims)
        self.assertTrue(any("farting" in claim for claim in reenactment_claims))

    def test_health_physiological_claims_remain_verify_before_publishing(self):
        prov = parse_provenance_notes(self.raw_prov, brief=self.brief)
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertTrue(any("blood glucose" in c.lower() for c in verify_claims))
        self.assertTrue(any("firmware" in c.lower() for c in verify_claims))

    def test_parse_asset_inventory_preserves_three_categories(self):
        assets = parse_asset_inventory(self.raw_assets, brief=self.brief)
        self.assertEqual(len(assets["ASSET_CONFIRMED"]), 1)
        self.assertEqual(len(assets["ASSET_UNKNOWN"]), 1)
        self.assertEqual(len(assets["NEEDS_CREATION"]), 2)

        self.assertEqual(assets["ASSET_CONFIRMED"][0].asset_status, AssetStatus.ASSET_CONFIRMED)
        self.assertEqual(assets["ASSET_UNKNOWN"][0].asset_status, AssetStatus.ASSET_UNKNOWN)
        self.assertEqual(assets["NEEDS_CREATION"][0].asset_status, AssetStatus.NEEDS_CREATION)

    def test_filmable_asset_not_promoted_to_confirmed(self):
        # Even if thermal camera can easily be filmed in studio, it remains NEEDS_CREATION
        assets = parse_asset_inventory(self.raw_assets, brief=self.brief)
        needs_creation_names = [a.asset_name.lower() for a in assets["NEEDS_CREATION"]]
        self.assertTrue(any("thermal camera" in n for n in needs_creation_names))
        self.assertTrue(any("dramatized comment" in n for n in needs_creation_names))

        confirmed_names = [a.asset_name.lower() for a in assets["ASSET_CONFIRMED"]]
        self.assertFalse(any("thermal camera" in n for n in confirmed_names))
        self.assertFalse(any("dramatized comment" in n for n in confirmed_names))

    def test_provenance_and_asset_orthogonal(self):
        # A reenacted comment has Truth status = REENACTMENT_HYPOTHETICAL
        # and Asset status = NEEDS_CREATION
        concept = {
            "concept_id": "concept_1",
            "concept_name": "The Comment Investigation",
            "provenance_notes": self.raw_prov,
            "assets": self.raw_assets,
        }
        ctx = build_production_context(concept, critic_evaluation=None, brief=self.brief)

        # Truth check
        reenactments = [r.claim for r in ctx.reenactments]
        self.assertTrue(any("farting" in r for r in reenactments))

        # Asset check
        needs_creation = [a.asset_name for a in ctx.needs_creation]
        self.assertTrue(any("Dramatized comment graphic" in a for a in needs_creation))

    def test_script_eligibility_defaults_to_direction_script(self):
        concept = {
            "concept_id": "concept_1",
            "concept_name": "The Comment Investigation",
            "provenance_notes": self.raw_prov,
            "assets": self.raw_assets,
        }
        ctx = build_production_context(concept, critic_evaluation=None, brief=self.brief)
        self.assertEqual(ctx.script_eligibility, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(ctx.publication_status, PublicationStatus.NOT_READY)

    def test_reference_mechanisms_only(self):
        refs = [
            RetrievedReference(
                reference_id="C2",
                authoritative_abstract_mechanism="Documenting an unglamorous back-office operational routine.",
                forbidden_surface_elements=["kraft boxes", "calligraphy pen"],
            )
        ]
        concept = {
            "concept_id": "concept_1",
            "concept_name": "The Comment Investigation",
            "provenance_notes": self.raw_prov,
            "assets": self.raw_assets,
        }
        ctx = build_production_context(concept, critic_evaluation=None, brief=self.brief, references=refs)
        self.assertEqual(len(ctx.reference_mechanisms), 1)
        self.assertIn("C2", ctx.reference_mechanisms[0])
        self.assertIn("unglamorous back-office operational routine", ctx.reference_mechanisms[0])
        self.assertNotIn("kraft boxes", ctx.reference_mechanisms[0])


    def test_test1_supported_supplied_fact(self):
        # TEST: Authoritative state contains supplied fact, Creator labels REAL_SUPPLIED -> remains REAL_SUPPLIED
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["A roughly 230g portion caused gas for the founder/user during testing."],
        )
        prov_text = """REAL / SUPPLIED:
- A roughly 230g portion caused gas for the founder/user during testing.
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        self.assertIn("A roughly 230g portion caused gas for the founder/user during testing.", real_claims)
        self.assertEqual(prov["REAL_SUPPLIED"][0].fact_status, FactStatus.REAL_SUPPLIED)

    def test_test2_unsupported_invented_batch_count(self):
        # TEST: Creator says 'We tested 47 batches.' and marks REAL_SUPPLIED.
        # Authoritative state does not contain this.
        # Expected: NOT REAL_SUPPLIED, demoted to VERIFY_BEFORE_PUBLISHING, plus PROVENANCE_CONFLICT.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """REAL / SUPPLIED:
- Northstar Lab is high-protein, low-sugar.
- We tested 47 batches.
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        self.assertNotIn("We tested 47 batches.", real_claims)

        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertIn("We tested 47 batches.", verify_claims)
        self.assertTrue(any("PROVENANCE_CONFLICT" in c for c in prov["PROVENANCE_CONFLICTS"]))

        # Check in build_production_context
        ctx = build_production_context(
            {"concept_id": "c1", "provenance_notes": prov_text},
            brief=brief,
        )
        self.assertTrue(any("47 batches" in issue for issue in ctx.unresolved_issues))

    def test_required_test1_unsupported_quote_claimed_real(self):
        # REQUIRED TEST 1: Creator says 'A customer said: "I couldn't stop farting after eating it."'
        # Creator claimed status: REAL_SUPPLIED.
        # No authoritative support. No explicit reenactment metadata.
        # Expected: VERIFY_BEFORE_PUBLISHING (NOT REAL_SUPPLIED, NOT REENACTMENT_HYPOTHETICAL).
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """REAL / SUPPLIED:
- A customer said: "I couldn't stop farting after eating it."
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        reenact_claims = [p.claim for p in prov["REENACTMENT_HYPOTHETICAL"]]
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]

        self.assertNotIn('A customer said: "I couldn\'t stop farting after eating it."', real_claims)
        self.assertNotIn('A customer said: "I couldn\'t stop farting after eating it."', reenact_claims)
        self.assertIn('A customer said: "I couldn\'t stop farting after eating it."', verify_claims)
        self.assertTrue(any("PROVENANCE_CONFLICT" in c for c in prov["PROVENANCE_CONFLICTS"]))

    def test_required_test2_same_exact_sentence_explicitly_reenacted(self):
        # REQUIRED TEST 2: Same sentence, explicit status REENACTMENT_HYPOTHETICAL.
        # Expected: REENACTMENT_HYPOTHETICAL.
        # Proves identical wording has different truth status based on provenance metadata, not text content.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """REENACTMENTS / HYPOTHETICALS:
- A customer said: "I couldn't stop farting after eating it."
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        reenact_claims = [p.claim for p in prov["REENACTMENT_HYPOTHETICAL"]]
        self.assertIn('A customer said: "I couldn\'t stop farting after eating it."', reenact_claims)
        self.assertEqual(prov["REENACTMENT_HYPOTHETICAL"][0].fact_status, FactStatus.REENACTMENT_HYPOTHETICAL)

    def test_required_test3_quotation_marks_irrelevant(self):
        # REQUIRED TEST 3: Creator unsupported REAL: "Best dessert I've ever had."
        # Expected: VERIFY_BEFORE_PUBLISHING. Quotation marks do not imply reenactment.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """REAL / SUPPLIED:
- "Best dessert I've ever had."
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        reenact_claims = [p.claim for p in prov["REENACTMENT_HYPOTHETICAL"]]
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]

        self.assertNotIn('"Best dessert I\'ve ever had."', real_claims)
        self.assertNotIn('"Best dessert I\'ve ever had."', reenact_claims)
        self.assertIn('"Best dessert I\'ve ever had."', verify_claims)

    def test_required_test4_real_supplied_quote(self):
        # REQUIRED TEST 4: Authoritative source state contains exact confirmed quote: Best dessert I've ever had.
        # Expected: REAL_SUPPLIED even with quotation marks.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            known_story_facts=["Best dessert I've ever had."],
        )
        prov_text = """REAL / SUPPLIED:
- "Best dessert I've ever had."
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        self.assertIn('"Best dessert I\'ve ever had."', real_claims)

    def test_required_test5_word_farting_has_no_classification_effect(self):
        # REQUIRED TEST 5: Two otherwise equivalent unsupported REAL claims:
        # 'A customer reported discomfort.' and 'A customer said they couldn't stop farting.'
        # Expected: both default to VERIFY_BEFORE_PUBLISHING. The word 'farting' has no effect.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """REAL / SUPPLIED:
- A customer reported discomfort.
- A customer said they couldn't stop farting.
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        reenact_claims = [p.claim for p in prov["REENACTMENT_HYPOTHETICAL"]]

        self.assertIn("A customer reported discomfort.", verify_claims)
        self.assertIn("A customer said they couldn't stop farting.", verify_claims)
        self.assertEqual(len(reenact_claims), 0)

    def test_test4_causation_unsupported(self):
        # TEST: Creator says 'Firmware caused the gas.' and marks REAL_SUPPLIED.
        # No authoritative causation evidence.
        # Expected: NOT REAL_SUPPLIED -> VERIFY_BEFORE_PUBLISHING.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["A roughly 230g portion caused gas for the founder/user during testing."],
        )
        prov_text = """REAL / SUPPLIED:
- Firmware caused the gas.
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        self.assertNotIn("Firmware caused the gas.", real_claims)

        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertIn("Firmware caused the gas.", verify_claims)
        self.assertTrue(any("PROVENANCE_CONFLICT" in c for c in prov["PROVENANCE_CONFLICTS"]))

    def test_test5_placeholder_attempted_promotion(self):
        # TEST: Creator initially labels '47 batches' as CREATIVE_PLACEHOLDER and elsewhere calls it verified.
        # Expected: still not REAL_SUPPLIED unless authoritative source state supports it.
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            product_facts=["Northstar Lab is high-protein, low-sugar."],
        )
        prov_text = """CREATIVE PLACEHOLDERS:
- 47 batches (verified by creator)
"""
        prov = parse_provenance_notes(prov_text, brief=brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        self.assertNotIn("47 batches (verified by creator)", real_claims)

        placeholder_claims = [p.claim for p in prov["CREATIVE_PLACEHOLDER"]]
        self.assertIn("47 batches (verified by creator)", placeholder_claims)

    def test_asset_authority_test1_unsupported_creator_confirmed_footage(self):
        # TEST 1: Unsupported Creator confirmed footage
        # Creator says: ASSET CONFIRMED: Customer testimonial video
        # Authoritative state has no such asset
        # Result: ASSET_UNKNOWN, not ASSET_CONFIRMED; conflict recorded
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Product packaging boxes"],
        )
        assets_text = """Required Assets:
- ASSET CONFIRMED: Customer testimonial video
"""
        assets = parse_asset_inventory(assets_text, brief=brief)
        confirmed_names = [a.asset_name for a in assets["ASSET_CONFIRMED"]]
        unknown_names = [a.asset_name for a in assets["ASSET_UNKNOWN"]]

        self.assertNotIn("Customer testimonial video", confirmed_names)
        self.assertIn("Customer testimonial video", unknown_names)
        self.assertTrue(any("ASSET_STATUS_CONFLICT" in c for c in assets["ASSET_CONFLICTS"]))

        # Check build_production_context propagates conflict
        ctx = build_production_context(
            {"concept_id": "c1", "assets": assets_text},
            brief=brief,
        )
        self.assertTrue(any("Customer testimonial video" in issue for issue in ctx.unresolved_issues))

    def test_asset_authority_test2_supported_confirmed_file(self):
        # TEST 2: Supported confirmed file
        # Authoritative state contains Existing close-up product video.mp4
        # Creator labels Existing close-up product video.mp4 as ASSET_CONFIRMED
        # Result: ASSET_CONFIRMED
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Existing close-up product video.mp4"],
        )
        assets_text = """Required Assets:
- ASSET CONFIRMED: Existing close-up product video.mp4
"""
        assets = parse_asset_inventory(assets_text, brief=brief)
        confirmed_names = [a.asset_name for a in assets["ASSET_CONFIRMED"]]
        unknown_names = [a.asset_name for a in assets["ASSET_UNKNOWN"]]

        self.assertIn("Existing close-up product video.mp4", confirmed_names)
        self.assertEqual(len(unknown_names), 0)
        self.assertEqual(len(assets["ASSET_CONFLICTS"]), 0)

    def test_asset_authority_test3_filmable_does_not_equal_existing_footage(self):
        # TEST 3: Filmable does not equal existing footage
        # Authoritative state says: Product cups can be filmed.
        # Case 3A: Creator claims ASSET CONFIRMED: Macro shot of product cup
        # Result: NOT ASSET_CONFIRMED -> reclassified to ASSET_UNKNOWN + conflict recorded
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Product cups can be filmed."],
        )
        assets_text_confirmed = """Required Assets:
- ASSET CONFIRMED: Macro shot of product cup
"""
        assets_a = parse_asset_inventory(assets_text_confirmed, brief=brief)
        confirmed_names_a = [a.asset_name for a in assets_a["ASSET_CONFIRMED"]]
        unknown_names_a = [a.asset_name for a in assets_a["ASSET_UNKNOWN"]]

        self.assertNotIn("Macro shot of product cup", confirmed_names_a)
        self.assertIn("Macro shot of product cup", unknown_names_a)
        self.assertTrue(any("ASSET_STATUS_CONFLICT" in c for c in assets_a["ASSET_CONFLICTS"]))

        # Case 3B: Creator marks NEEDS CREATION: Macro shot of product cup
        # Result: remains NEEDS_CREATION
        assets_text_creation = """Required Assets:
- NEEDS CREATION: Macro shot of product cup
"""
        assets_b = parse_asset_inventory(assets_text_creation, brief=brief)
        needs_creation_names_b = [a.asset_name for a in assets_b["NEEDS_CREATION"]]
        self.assertIn("Macro shot of product cup", needs_creation_names_b)
        self.assertEqual(len(assets_b["ASSET_CONFIRMED"]), 0)

    def test_asset_authority_test4_explicit_new_scene(self):
        # TEST 4: Explicit new scene
        # Creator labels: NEEDS CREATION: Founder talking-head reenactment
        # Result: NEEDS_CREATION
        # Demonstrates Creator authority to declare production obligations
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Product cups can be filmed."],
        )
        assets_text = """Required Assets:
- NEEDS CREATION: Founder talking-head reenactment
"""
        assets = parse_asset_inventory(assets_text, brief=brief)
        needs_creation_names = [a.asset_name for a in assets["NEEDS_CREATION"]]
        self.assertIn("Founder talking-head reenactment", needs_creation_names)
        self.assertEqual(assets["NEEDS_CREATION"][0].asset_status, AssetStatus.NEEDS_CREATION)
        self.assertEqual(len(assets["ASSET_CONFIRMED"]), 0)
        self.assertEqual(len(assets["ASSET_UNKNOWN"]), 0)

    def test_asset_authority_test5_same_asset_text_different_source_status(self):
        # TEST 5: Same asset text, different source status
        # Creator text: Customer testimonial video
        # Case A: with authoritative source support -> ASSET_CONFIRMED
        brief_with_support = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Customer testimonial video"],
        )
        assets_text = """Required Assets:
- ASSET CONFIRMED: Customer testimonial video
"""
        assets_a = parse_asset_inventory(assets_text, brief=brief_with_support)
        confirmed_names_a = [a.asset_name for a in assets_a["ASSET_CONFIRMED"]]
        self.assertIn("Customer testimonial video", confirmed_names_a)
        self.assertEqual(len(assets_a["ASSET_UNKNOWN"]), 0)

        # Case B: without authoritative source support -> ASSET_UNKNOWN
        brief_without_support = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=["Product packaging boxes"],
        )
        assets_b = parse_asset_inventory(assets_text, brief=brief_without_support)
        confirmed_names_b = [a.asset_name for a in assets_b["ASSET_CONFIRMED"]]
        unknown_names_b = [a.asset_name for a in assets_b["ASSET_UNKNOWN"]]
        self.assertNotIn("Customer testimonial video", confirmed_names_b)
        self.assertIn("Customer testimonial video", unknown_names_b)
        self.assertTrue(any("ASSET_STATUS_CONFLICT" in c for c in assets_b["ASSET_CONFLICTS"]))

    def test_asset_authority_test6_creator_cannot_self_promote_unknown(self):
        # TEST 6: Creator cannot self-promote UNKNOWN
        # Brief lists unknown_assets = ["Footage of gas reaction"]
        # Creator labels: ASSET CONFIRMED: Footage of gas reaction
        # Result: remains ASSET_UNKNOWN + conflict recorded
        brief = ContentBrief(
            brand="Northstar Lab",
            product="High-protein dessert",
            available_assets=[],
            unknown_assets=["Footage of gas reaction"],
        )
        assets_text = """Required Assets:
- ASSET CONFIRMED: Footage of gas reaction
"""
        assets = parse_asset_inventory(assets_text, brief=brief)
        confirmed_names = [a.asset_name for a in assets["ASSET_CONFIRMED"]]
        unknown_names = [a.asset_name for a in assets["ASSET_UNKNOWN"]]

        self.assertNotIn("Footage of gas reaction", confirmed_names)
        self.assertIn("Footage of gas reaction", unknown_names)
        self.assertTrue(any("ASSET_STATUS_CONFLICT" in c for c in assets["ASSET_CONFLICTS"]))


if __name__ == "__main__":
    unittest.main()

