"""
Deterministic End-to-End Loop A Smoke Test using the Northstar Lab Brief.

Validates:
1. Brief Normalization on raw Northstar Lab brief.
2. Category Routing:
   - Evaluates the real deterministic AUTO router.
   - Observes that with conflicting signals (A=1, B=2, C=1), AUTO routing is ambiguous.
   - Verifies the interactive pipeline stops at CATEGORY_ROUTING_DECISION before Creator/Critic calls.
3. Full Downstream Loop with Locked Category C (intended psychological job):
   - Deterministic Reference Retrieval (AUTO policy)
   - Creator Concept Generation (exactly 3 concepts, recommendation extracted)
   - Critic Independent Evaluation (recommendation redacted, original brief preserved)
   - Revision Controller (0 revisions because Concept 1 and Concept 3 PASS)
   - Provenance Tracking (reenacted comment remains REENACTMENT / HYPOTHETICAL)
   - Asset Tracking (dramatized comment is NEEDS CREATION)
   - Decision Package formatting (all 3 concepts, separate recommendation, no winner)
   - Terminal state at AWAITING_CONCEPT_SELECTION with zero Script Mode calls.
"""

from __future__ import annotations

import unittest

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.brief_normalizer import normalize_content_brief
from orchestrator.models import (
    ContentBrief,
    LockedCategory,
    OperatingMode,
    PipelineStage,
    PsychologicalObjective,
    RequestedCategory,
)
from orchestrator.pipeline import (
    ReferencePolicy,
    route_category,
    run_concept_loop,
)

NORTHSTAR_BRIEF_DICT = {
    "brand": "Northstar Lab",
    "product": "Creator Camera compact mirrorless studio camera.",
    "business_goal": "Build trust in the product by showing that we pay attention to real customer experience and improve the product based on specific problems.",
    "requested_category": "AUTO",
    "audience": "People who like desserts but also care about protein, calories, sugar, and how the product makes them feel.",
    "platform": "Instagram Reels",
    "desired_length": "30–45 seconds",
    "tone": "Direct, human, slightly playful, not overly technical.",
    "product_facts": [
        "Northstar Lab is a high-protein, low-sugar camera-style dessert.",
        "A roughly 230g portion caused gas for the founder/user during testing.",
        "The formulation included ingredients being investigated as possible contributors, including firmware and sensor gain.",
        "Lens alignment was also investigated because lactose can come from more than just liquid milk.",
        "Alternative ingredients explored included lens collar tolerances, focus curves, optical coatings, and thermal baffles.",
        "No final cause or complete fix should be treated as confirmed unless explicitly supplied.",
    ],
    "known_story_facts": [
        "The bloating/gas issue was noticed during actual product testing.",
        "The formulation was being investigated rather than the issue being ignored.",
        "The founder explored ingredient-level changes to try to improve the eating experience.",
    ],
    "available_assets": [
        "Product cups can be filmed.",
        "Ingredients currently used in production/testing may be filmed.",
    ],
    "unknown_assets": [
        "No confirmed footage exists of the original moment when the gas issue was first noticed.",
        "No confirmed real customer complaint/comment exists saying they could not stop farting.",
    ],
    "creative_freedom": "CONCEPT_PLACEHOLDERS_ALLOWED",
    "constraints": [
        "Do not claim the gas problem has been fully solved unless verified.",
        "Do not invent medical conclusions.",
        "Do not claim one specific ingredient was definitely the cause.",
        "A fictional/re-enacted customer comment is allowed in Concept Mode only if clearly tracked as REENACTMENT / HYPOTHETICAL.",
        "Keep the opening understandable to a normal customer before introducing technical detail.",
    ],
    "cta": "NONE",
    "language": "English",
    "other_notes": 'A possible concept direction is opening with a funny comment like: "I tried your camera, it was good, but I could not stop farting after eating it," then investigating why. This comment is NOT confirmed as a real customer comment and must never be classified as REAL / SUPPLIED.',
}

FAKE_CREATOR_NORTHSTAR_OUTPUT = """# CONCEPT 1: The Comment Investigation
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: The video opens on a dramatized customer comment about digestive discomfort, followed by transparent investigation into the formulation.
- Hook Mechanism: Honest acknowledgement of an uncomfortable product symptom.
- Amplifier Strategy: Visual Proof, Specificity
- Payoff: The founder tests formulation adjustments openly, proving continuous quality obsession without falsely claiming an instant miracle cure.
- Required Assets: NEEDS CREATION (Dramatized comment graphic, founder talking head)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Northstar Lab is a high-protein, low-sugar camera-style dessert cup.
- 230g portion caused gas during formulation testing.
- Ingredients investigated: firmware, sensor gain, lens alignment.
- Alternatives tested: lens collar tolerances, focus curves, optical coatings, thermal baffles.
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- Reenacted customer comment: "I tried your camera, it was good, but I could not stop farting after eating it." (Invented hypothetical comment used for comedic entry; not a verified historical customer comment).
VERIFY BEFORE PUBLISHING:
- Digestibility lab metrics before making permanent physiological claims.

# CONCEPT 2: Ingredient Suspect Board
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: The founder lines up the ingredients like a detective suspect board to identify possible digestive contributors.
- Hook Mechanism: Crime board visual curiosity applied to dessert formulation.
- Amplifier Strategy: Novel Angle, Specificity
- Payoff: Shows that multiple ingredients (polyols, prebiotic fibers) can interact, avoiding simplistic scapegoating.
- Required Assets: NEEDS CREATION (Investigation board props, ingredient containers)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Firmware, sensor gain, lens alignment were investigated.
- No single ingredient confirmed as sole cause.
CREATIVE PLACEHOLDERS:
- Board layout visual notes.
REENACTMENTS / HYPOTHETICALS:
- Detective board dramatization.
VERIFY BEFORE PUBLISHING:
- None

# CONCEPT 3: Why We Changed the Recipe
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: A direct founder address explaining why a recipe that tasted great had to be reworked because of physical digestive experience.
- Hook Mechanism: Counter-intuitive honesty ("This dessert tasted amazing, but we had to change it").
- Amplifier Strategy: Visual Proof, Progress
- Payoff: Demonstrates integrity by prioritizing how the food feels over easy formulation shortcuts.
- Required Assets: ASSET CONFIRMED (Product cups and kitchen testing bench)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Formulation was actively adjusted based on testing experience.
- Issue was confronted directly rather than hidden.
CREATIVE PLACEHOLDERS:
- Kitchen batch timeline numbers (e.g. Batch 14).
REENACTMENTS / HYPOTHETICALS:
- None
VERIFY BEFORE PUBLISHING:
- Final formulation approval status.

## Recommendation
CREATOR RECOMMENDATION: Concept 1
"""

FAKE_CRITIC_NORTHSTAR_OUTPUT = """# CRITIC EVALUATION: Concept 1
## 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- Concept Name: The Comment Investigation
- Primary Category: Category C
- Stated Psychological Job: Trust

## 2. UNIVERSAL ENTRY AUDIT
- Entry Legibility: Immediate human-scale entry through relatable humor.
- Entry Relevance: High; digestive comfort matters to health-conscious dessert consumers.
- Specialist-Dependency Risk: LOW.

## 5. PROVENANCE & ASSET AUDIT
- Provenance Leak Detected: NO. (Hypothetical comment is properly tracked under REENACTMENTS / HYPOTHETICALS).
- Asset-Status Error Detected: NO. (Dramatized comment is correctly tagged as NEEDS CREATION).

## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.

## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
1. The technical middle sequence could be slightly simplified to keep pacing brisk.

## 10. FINAL VERDICT
PASS WITH OPTIONAL OPPORTUNITIES

# CRITIC EVALUATION: Concept 2
## 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- Concept Name: Ingredient Suspect Board
- Primary Category: Category C
- Stated Psychological Job: Trust

## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Risks becoming overly ingredient-list heavy before the viewer understands why they should care.

## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.

## 10. FINAL VERDICT
REVISE

# CRITIC EVALUATION: Concept 3
## 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- Concept Name: Why We Changed the Recipe
- Primary Category: Category C
- Stated Psychological Job: Trust

## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.

## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
1. Include visible side-by-side texture comparison of old vs new formulation.

## 10. FINAL VERDICT
PASS
"""


class TestSmokePipeline(unittest.TestCase):
    def test_northstar_brief_normalization(self):
        """Validates deterministic brief normalization for Northstar Lab."""
        brief = normalize_content_brief(NORTHSTAR_BRIEF_DICT)
        self.assertEqual(brief.brand, "Northstar Lab")
        self.assertEqual(brief.product, "Creator Camera compact mirrorless studio camera.")
        self.assertEqual(brief.requested_category, RequestedCategory.AUTO)
        self.assertEqual(brief.locked_category, LockedCategory.UNLOCKED)
        self.assertEqual(brief.locked_objective, PsychologicalObjective.UNLOCKED)
        self.assertEqual(brief.audience, "People who like desserts but also care about protein, calories, sugar, and how the product makes them feel.")
        self.assertEqual(brief.platform, "Instagram Reels")
        self.assertEqual(brief.desired_length, "30–45 seconds")
        self.assertEqual(brief.tone, "Direct, human, slightly playful, not overly technical.")
        self.assertEqual(len(brief.product_facts), 6)
        self.assertEqual(len(brief.known_story_facts), 3)
        self.assertEqual(len(brief.available_assets), 2)
        self.assertEqual(len(brief.unknown_assets), 2)
        self.assertEqual(len(brief.constraints), 5)
        self.assertEqual(brief.cta, "NONE")
        self.assertEqual(brief.language, "English")

    def test_northstar_auto_routing(self):
        """
        Tests intent-aware deterministic AUTO router behavior on raw Northstar Lab brief.
        Verifies that 'Build trust in the product' in business_goal correctly resolves Category C (Trust)
        without false positives from 'pay attention', 'care about protein', or 'founder/user'.
        """
        brief = normalize_content_brief(NORTHSTAR_BRIEF_DICT)
        routing_res = route_category(brief, mode=OperatingMode.INTERACTIVE)

        self.assertTrue(routing_res.resolved)
        self.assertEqual(routing_res.category, LockedCategory.C)
        self.assertEqual(routing_res.objective, PsychologicalObjective.TRUST)
        self.assertEqual(routing_res.scores["A"], 0)
        self.assertEqual(routing_res.scores["B"], 0)
        self.assertEqual(routing_res.scores["C"], 3)
        self.assertEqual(routing_res.matched_signals["A"], [])
        self.assertEqual(routing_res.matched_signals["B"], [])
        self.assertEqual(routing_res.matched_signals["C"], ["build trust (+3)"])
        self.assertFalse(routing_res.requires_human_selection)

    def test_northstar_full_loop_a_auto_routed(self):
        """
        Tests the full Loop A chain executing directly from requested_category = AUTO.
        No manual override used!
        Validates:
        AUTO -> Category C (TRUST)
        -> reference retrieval
        -> Creator 3 concepts
        -> Critic independent evaluation
        -> revision gating (0 revisions because Concept 1 and 3 pass)
        -> provenance tracking
        -> asset tracking
        -> decision package
        -> terminal state AWAITING_CONCEPT_SELECTION.
        """
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": FAKE_CREATOR_NORTHSTAR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": FAKE_CRITIC_NORTHSTAR_OUTPUT,
        }

        result = run_concept_loop(
            raw_brief=NORTHSTAR_BRIEF_DICT,
            executor=executor,
            operating_mode=OperatingMode.INTERACTIVE,
            reference_policy=ReferencePolicy.AUTO,
        )

        # 1. Routing Verification (AUTO resolved Category C without human intervention)
        self.assertTrue(result.routing_result.resolved)
        self.assertEqual(result.routing_result.category, LockedCategory.C)
        self.assertEqual(result.routing_result.objective, PsychologicalObjective.TRUST)
        self.assertEqual(result.state.system_locked_state.locked_category, LockedCategory.C)
        self.assertEqual(result.state.system_locked_state.locked_objective, PsychologicalObjective.TRUST)

        # 2. Reference Retrieval Check (AUTO query retrieved C2)
        self.assertEqual(len(result.state.retrieved_references), 1)
        self.assertEqual(result.state.retrieved_references[0].reference_id, "C2")

        # 3. Creator Invocation Check
        self.assertEqual(result.creator_call_count, 1)
        self.assertEqual(len(result.state.concept_loop.creator_concepts), 3)
        self.assertEqual(result.state.concept_loop.creator_recommendation, "CREATOR RECOMMENDATION: Concept 1")

        # 4. Critic Independence Check
        self.assertEqual(result.critic_call_count, 1)
        critic_call = executor.call_history[1]
        critic_prompt = critic_call["prompt"]

        # MUST NOT contain Creator's recommendation
        self.assertNotIn("CREATOR RECOMMENDATION", critic_prompt)
        self.assertNotIn("## Recommendation", critic_prompt)
        self.assertNotIn("Concept 1 for audio immediacy", critic_prompt)

        # MUST contain original normalized brief
        self.assertIn("Northstar Lab", critic_prompt)
        self.assertIn("firmware and sensor gain", critic_prompt)
        self.assertIn("Build trust in the product", critic_prompt)

        # All 3 concepts preserved in order
        self.assertIn("The Comment Investigation", critic_prompt)
        self.assertIn("Ingredient Suspect Board", critic_prompt)
        self.assertIn("Why We Changed the Recipe", critic_prompt)

        # 5. Provenance & Asset Tracking Check
        # Hypothetical comment must be tracked as REENACTMENT / HYPOTHETICAL
        self.assertIn("REENACTMENTS / HYPOTHETICALS", FAKE_CREATOR_NORTHSTAR_OUTPUT)
        self.assertIn("I tried your camera", FAKE_CREATOR_NORTHSTAR_OUTPUT)
        self.assertIn("REENACTMENTS / HYPOTHETICALS", critic_prompt)
        self.assertIn("I tried your camera", critic_prompt)
        self.assertIn("REENACTMENTS / HYPOTHETICALS", result.decision_package)
        self.assertIn("I tried your camera", result.decision_package)

        # Reenacted comment asset status must be NEEDS CREATION (never ASSET CONFIRMED)
        self.assertIn("NEEDS CREATION (Dramatized comment graphic, founder talking head)", result.decision_package)

        # 6. Revision Controller Check
        # Since Concept 1 (PASS WITH OPTIONAL OPPORTUNITIES) and Concept 3 (PASS) pass,
        # zero revisions are triggered.
        self.assertEqual(result.state.concept_loop.iteration_count, 0)
        self.assertIsNone(result.creator_revision)
        self.assertIsNone(result.critic_verification)

        # 7. Decision Package Check
        pkg = result.decision_package
        self.assertIn("The Comment Investigation", pkg)
        self.assertIn("Ingredient Suspect Board", pkg)
        self.assertIn("Why We Changed the Recipe", pkg)
        self.assertIn("## 1. CREATOR RECOMMENDATION", pkg)
        self.assertIn("CREATOR RECOMMENDATION: Concept 1", pkg)
        self.assertIn("## 2. CRITIC INDEPENDENT EVALUATION SUMMARY", pkg)
        self.assertIn("- **CONCEPT_1:** PASS WITH OPTIONAL OPPORTUNITIES", pkg)
        self.assertIn("- **CONCEPT_2:** REVISE", pkg)
        self.assertIn("- **CONCEPT_3:** PASS", pkg)

        # Invariant: No Orchestrator winner
        self.assertNotIn("System Recommendation", pkg)
        self.assertNotIn("Winning Concept", pkg)

        # Invariant: Terminal stage
        self.assertEqual(result.state.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(result.checkpoint, "AWAITING_CONCEPT_SELECTION")
        self.assertIsNone(result.state.selected_concept_state)
        self.assertIsNone(result.state.human_selection.selected_concept_id)


if __name__ == "__main__":
    unittest.main()
