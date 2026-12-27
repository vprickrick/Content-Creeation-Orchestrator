"""
Unit tests for ContentBrief Normalization layer (Phase 4).
"""

import json
import unittest

from orchestrator.brief_normalizer import normalize_content_brief
from orchestrator.models import (
    ContentBrief,
    CreativeFreedom,
    LockedCategory,
    PsychologicalObjective,
    RequestedCategory,
)


class TestBriefNormalizer(unittest.TestCase):
    """Tests deterministic ContentBrief normalization, field preservation, and validation."""

    def test_minimal_valid_brief(self):
        raw = {"brand": "Northstar Lab", "product": "Creator Camera"}
        brief = normalize_content_brief(raw)

        self.assertEqual(brief.brand, "Northstar Lab")
        self.assertEqual(brief.product, "Creator Camera")
        self.assertEqual(brief.business_goal, "UNKNOWN")
        self.assertEqual(brief.requested_category, RequestedCategory.AUTO)
        self.assertEqual(brief.locked_category, LockedCategory.UNLOCKED)
        self.assertEqual(brief.locked_objective, PsychologicalObjective.UNLOCKED)
        self.assertEqual(brief.audience, "UNKNOWN")
        self.assertEqual(brief.platform, "UNKNOWN")
        self.assertEqual(brief.desired_length, "UNKNOWN")
        self.assertEqual(brief.tone, "UNKNOWN")
        self.assertEqual(brief.product_facts, [])
        self.assertEqual(brief.known_story_facts, [])
        self.assertEqual(brief.available_assets, [])
        self.assertEqual(brief.unknown_assets, [])
        self.assertEqual(brief.creative_freedom, CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED)
        self.assertEqual(brief.constraints, [])
        self.assertEqual(brief.cta, "UNKNOWN")
        self.assertEqual(brief.user_references, [])
        self.assertEqual(brief.production_limitations, [])
        self.assertEqual(brief.language, "en")
        self.assertEqual(brief.other_notes, "UNKNOWN")

    def test_21_fields_preservation(self):
        raw = {
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "business_goal": "Drive online store orders",
            "requested_category": "B",
            "locked_category": "B",
            "locked_objective": "ATTACHMENT",
            "audience": "Fitness enthusiasts",
            "platform": "TikTok",
            "desired_length": "30-45s",
            "tone": "Authentic and gritty",
            "product_facts": ["18g protein", "No added sugar", "320 calories"],
            "known_story_facts": ["Founder failed 12 times in kitchen"],
            "available_assets": ["B-roll of kitchen mixer"],
            "unknown_assets": ["Finished packaging footage"],
            "creative_freedom": "CONCEPT_PLACEHOLDERS_ALLOWED",
            "constraints": ["No medical claims"],
            "cta": "Link in bio",
            "user_references": ["https://tiktok.com/@example"],
            "production_limitations": ["Single creator shooting on phone"],
            "language": "ar",
            "other_notes": "Target GCC markets first",
        }
        brief = normalize_content_brief(raw)

        self.assertEqual(brief.brand, "Northstar Lab")
        self.assertEqual(brief.product, "Creator Camera")
        self.assertEqual(brief.business_goal, "Drive online store orders")
        self.assertEqual(brief.requested_category, RequestedCategory.B)
        self.assertEqual(brief.locked_category, LockedCategory.B)
        self.assertEqual(brief.locked_objective, PsychologicalObjective.ATTACHMENT)
        self.assertEqual(brief.audience, "Fitness enthusiasts")
        self.assertEqual(brief.platform, "TikTok")
        self.assertEqual(brief.desired_length, "30-45s")
        self.assertEqual(brief.tone, "Authentic and gritty")
        self.assertEqual(brief.product_facts, ["18g protein", "No added sugar", "320 calories"])
        self.assertEqual(brief.known_story_facts, ["Founder failed 12 times in kitchen"])
        self.assertEqual(brief.available_assets, ["B-roll of kitchen mixer"])
        self.assertEqual(brief.unknown_assets, ["Finished packaging footage"])
        self.assertEqual(brief.creative_freedom, CreativeFreedom.CONCEPT_PLACEHOLDERS_ALLOWED)
        self.assertEqual(brief.constraints, ["No medical claims"])
        self.assertEqual(brief.cta, "Link in bio")
        self.assertEqual(brief.user_references, ["https://tiktok.com/@example"])
        self.assertEqual(brief.production_limitations, ["Single creator shooting on phone"])
        self.assertEqual(brief.language, "ar")
        self.assertEqual(brief.other_notes, "Target GCC markets first")

    def test_unknown_preservation_no_inference(self):
        # Brief with only brand, product, and constraints
        raw = {
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "constraints": ["Budget under $500"],
        }
        brief = normalize_content_brief(raw)

        # Confirm that no synthetic demographic, audience, or platform inferences occurred
        self.assertEqual(brief.audience, "UNKNOWN")
        self.assertEqual(brief.platform, "UNKNOWN")
        self.assertEqual(brief.tone, "UNKNOWN")
        self.assertEqual(brief.cta, "UNKNOWN")
        self.assertEqual(brief.business_goal, "UNKNOWN")
        self.assertEqual(brief.product_facts, [])
        self.assertEqual(brief.known_story_facts, [])
        self.assertEqual(brief.available_assets, [])
        self.assertEqual(brief.unknown_assets, [])

    def test_explicit_category_preservation(self):
        # Category A
        brief_a = normalize_content_brief({"brand": "B", "product": "P", "requested_category": "A"})
        self.assertEqual(brief_a.requested_category, RequestedCategory.A)
        self.assertEqual(brief_a.locked_category, LockedCategory.UNLOCKED)

        # Category B
        brief_b = normalize_content_brief({"brand": "B", "product": "P", "requested_category": "Category B"})
        self.assertEqual(brief_b.requested_category, RequestedCategory.B)

        # Category C
        brief_c = normalize_content_brief({"brand": "B", "product": "P", "requested_category": "C"})
        self.assertEqual(brief_c.requested_category, RequestedCategory.C)

    def test_auto_remains_unlocked(self):
        brief_auto = normalize_content_brief({"brand": "B", "product": "P", "requested_category": "AUTO"})
        self.assertEqual(brief_auto.requested_category, RequestedCategory.AUTO)
        self.assertEqual(brief_auto.locked_category, LockedCategory.UNLOCKED)
        self.assertEqual(brief_auto.locked_objective, PsychologicalObjective.UNLOCKED)

    def test_missing_brand_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_content_brief({"product": "Creator Camera"})
        self.assertIn("brand", str(ctx.exception).lower())

        with self.assertRaises(ValueError):
            normalize_content_brief({"brand": "   ", "product": "Creator Camera"})

    def test_missing_product_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_content_brief({"brand": "Northstar Lab"})
        self.assertIn("product", str(ctx.exception).lower())

        with self.assertRaises(ValueError):
            normalize_content_brief({"brand": "Northstar Lab", "product": ""})

    def test_json_string_input(self):
        raw_json = json.dumps({"brand": "Northstar Lab", "product": "Creator Camera", "language": "en"})
        brief = normalize_content_brief(raw_json)
        self.assertEqual(brief.brand, "Northstar Lab")
        self.assertEqual(brief.product, "Creator Camera")
        self.assertEqual(brief.language, "en")

    def test_content_brief_passthrough(self):
        raw = {"brand": "Northstar Lab", "product": "Creator Camera"}
        first_pass = normalize_content_brief(raw)
        second_pass = normalize_content_brief(first_pass)
        self.assertEqual(first_pass, second_pass)

    def test_single_string_list_conversion(self):
        raw = {
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "product_facts": "High protein 20g per cup",
            "constraints": "Keep under 60 seconds",
        }
        brief = normalize_content_brief(raw)
        self.assertEqual(brief.product_facts, ["High protein 20g per cup"])
        self.assertEqual(brief.constraints, ["Keep under 60 seconds"])

    def test_invalid_category_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_content_brief({"brand": "B", "product": "P", "requested_category": "D"})
        self.assertIn("invalid requested category", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
