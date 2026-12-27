"""
Comprehensive unit and integration tests for Loop A (Concept Development) Pipeline.
Tests verify routing, references, creator, critic, revision gating, state immutability,
and fail-closed invariants using deterministic FakeModelExecutor.
"""

from __future__ import annotations

import unittest
from typing import Optional

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.integrity import IntegrityViolationError
from orchestrator.models import (
    ContentBrief,
    IdeationMode,
    LockedCategory,
    OperatingMode,
    PipelineStage,
    PsychologicalObjective,
    RequestedCategory,
)
from orchestrator.pipeline import (
    AUTO_ROUTING_MIN_LEAD,
    AUTO_ROUTING_MIN_SCORE,
    AutoCategoryAmbiguousError,
    CategoryRoutingResult,
    CreatorOutputInvalidError,
    CriticOutputInvalidError,
    ReferencePolicy,
    parse_creator_concepts,
    parse_critic_evaluations,
    route_category,
    run_concept_loop,
)


# Canned fixtures

VALID_CREATOR_OUTPUT = """# CONCEPT 1: The Feather Drop
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: A feather and titanium watch fall together
- Hook Mechanism: Kinetic mismatch
- Amplifier Strategy: Visual Proof, Incongruence
- Payoff: Both land simultaneously
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Grade 5 titanium
CREATIVE PLACEHOLDERS:
- 10-meter drop chamber

# CONCEPT 2: The Whisper Beat
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: Pin-drop silence broken by watch clasp
- Hook Mechanism: Audio pattern break
- Amplifier Strategy: Specificity
- Payoff: Crisp snap
- Required Assets: ASSET CONFIRMED
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Sub-40g weight

# CONCEPT 3: The Ice Thaw
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: Frozen block reveals running watch
- Hook Mechanism: Expectation ladder
- Amplifier Strategy: Uncertainty
- Payoff: Screen lights up
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- None

## Recommendation
I recommend Concept 2 for audio immediacy.
"""

CRITIC_OUTPUT_PASS = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
Enhance lighting at drop point.
## 10. FINAL VERDICT
PASS

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
Slightly tighten audio snap.
## 10. FINAL VERDICT
PASS WITH OPTIONAL OPPORTUNITIES

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Ice thawing takes too long.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
None identified.
## 10. FINAL VERDICT
REVISE
"""

CRITIC_OUTPUT_ALL_REVISE = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Hook is too slow.
## 10. FINAL VERDICT
REVISE

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Clasp snap lacks context.
## 10. FINAL VERDICT
REVISE

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Thaw timing is unviable.
## 10. FINAL VERDICT
REVISE
"""

CRITIC_OUTPUT_MIXED_FAIL = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Weak prediction gap.
## 10. FINAL VERDICT
REVISE

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Surface reskin of reference video.
## 10. FINAL VERDICT
FAIL

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Pacing failure.
## 10. FINAL VERDICT
FAIL
"""

CREATOR_REVISION_OUTPUT = """# FEEDBACK DISPOSITION
- REJECT: Critic suggested removing the ice thaw, but thermal contrast creates the essential attention hook.
- ACCEPT: Tightened hook pacing in Concept 1 to 1.5 seconds.
- ACCEPT: Added acoustic soundboard context to Concept 2.

# CONCEPT 1: The Feather Drop V2
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: Instantaneous vacuum release
- Hook Mechanism: Kinetic mismatch
- Amplifier Strategy: Visual Proof
- Payoff: Simultaneous impact
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Grade 5 titanium

# CONCEPT 2: The Acoustic Snap
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: Sound booth acoustic capture
- Hook Mechanism: Audio pattern break
- Amplifier Strategy: Specificity
- Payoff: Crisp snap waveform
- Required Assets: ASSET CONFIRMED
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Sub-40g weight

# CONCEPT 3: The Thermal Contrast
- Primary Category: Category A
- Psychological Objective: Attention
- Core Premise: Thermal camera shows frozen block melting instantly
- Hook Mechanism: Expectation ladder
- Amplifier Strategy: Uncertainty
- Payoff: Watch operational
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- None
"""


class TestCategoryRouting(unittest.TestCase):
    """Tests 1-8: Explicit and AUTO Category/Objective Routing."""

    def test_explicit_category_a(self):
        # 1. Explicit A -> ATTENTION
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.A)
        self.assertEqual(res.objective, PsychologicalObjective.ATTENTION)
        self.assertFalse(res.requires_human_selection)

    def test_explicit_category_b(self):
        # 2. Explicit B -> ATTACHMENT
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.B)
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.B)
        self.assertEqual(res.objective, PsychologicalObjective.ATTACHMENT)
        self.assertFalse(res.requires_human_selection)

    def test_explicit_category_c(self):
        # 3. Explicit C -> TRUST
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.C)
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.C)
        self.assertEqual(res.objective, PsychologicalObjective.TRUST)
        self.assertFalse(res.requires_human_selection)

    def test_auto_clear_category_a(self):
        # 4. AUTO with clear A signals resolves A
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Maximize viral reach on TikTok",
            other_notes="We need to stop the scroll with unexpected pattern break.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.A)
        self.assertEqual(res.objective, PsychologicalObjective.ATTENTION)
        self.assertGreaterEqual(res.scores["A"], AUTO_ROUTING_MIN_SCORE)
        self.assertGreaterEqual(res.scores["A"] - res.scores["B"], AUTO_ROUTING_MIN_LEAD)

    def test_auto_clear_category_b(self):
        # 5. AUTO with clear B signals resolves B
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Tell our founder story and founder journey",
            other_notes="Show our journey and why we started.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.B)
        self.assertEqual(res.objective, PsychologicalObjective.ATTACHMENT)
        self.assertGreaterEqual(res.scores["B"], AUTO_ROUTING_MIN_SCORE)
        self.assertGreaterEqual(res.scores["B"] - res.scores["A"], AUTO_ROUTING_MIN_LEAD)

    def test_auto_clear_category_c(self):
        # 6. AUTO with clear C signals resolves C
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Build trust and show proof",
            other_notes="Address skepticism through transparency.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.C)
        self.assertEqual(res.objective, PsychologicalObjective.TRUST)
        self.assertGreaterEqual(res.scores["C"], AUTO_ROUTING_MIN_SCORE)
        self.assertGreaterEqual(res.scores["C"] - res.scores["A"], AUTO_ROUTING_MIN_LEAD)

    def test_negative_polysemy_pay_attention(self):
        # Negative Polysemy: 'pay attention' does NOT score Category A
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="We pay attention to every customer complaint.",
        )
        res = route_category(brief)
        self.assertEqual(res.scores["A"], 0)
        self.assertNotIn("attention", res.matched_signals["A"])

    def test_negative_polysemy_care_about_calories(self):
        # Negative Polysemy: 'care' alone does NOT score Category B
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            audience="Our customers care about calories and sugar.",
            business_goal="Introduce a delicious healthy snack.",
        )
        res = route_category(brief)
        self.assertEqual(res.scores["B"], 0)
        self.assertNotIn("care", res.matched_signals["B"])

    def test_negative_polysemy_founder_tested(self):
        # Negative Polysemy: 'founder' alone does NOT score Category B
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="The founder tested the dessert yesterday.",
        )
        res = route_category(brief)
        self.assertEqual(res.scores["B"], 0)
        self.assertNotIn("founder", res.matched_signals["B"])

    def test_negative_polysemy_heating_process(self):
        # Negative Polysemy: 'process' in factual context does NOT score Category C
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            product_facts=["The product facts include a heating process."],
            business_goal="Promote our new beverage line.",
        )
        res = route_category(brief)
        self.assertEqual(res.scores["C"], 0)

    def test_positive_control_category_a(self):
        # Positive Control A: 'Increase reach and create a scroll-stopping viral video'
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Increase reach and create a scroll-stopping viral video.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.A)
        self.assertEqual(res.objective, PsychologicalObjective.ATTENTION)
        self.assertGreaterEqual(res.scores["A"], 3)
        self.assertEqual(res.scores["B"], 0)
        self.assertEqual(res.scores["C"], 0)

    def test_positive_control_category_b(self):
        # Positive Control B: 'Tell the founder journey and why we started Northstar Lab so people feel connected to the brand'
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Tell the founder journey and why we started Northstar Lab so people feel connected to the brand.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.B)
        self.assertEqual(res.objective, PsychologicalObjective.ATTACHMENT)
        self.assertGreaterEqual(res.scores["B"], 3)
        self.assertEqual(res.scores["A"], 0)
        self.assertEqual(res.scores["C"], 0)

    def test_positive_control_category_c(self):
        # Positive Control C: 'Build trust by showing how we test and improve the product'
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Build trust by showing how we test and improve the product.",
        )
        res = route_category(brief)
        self.assertTrue(res.resolved)
        self.assertEqual(res.category, LockedCategory.C)
        self.assertEqual(res.objective, PsychologicalObjective.TRUST)
        self.assertGreaterEqual(res.scores["C"], 3)
        self.assertEqual(res.scores["A"], 0)
        self.assertEqual(res.scores["B"], 0)

    def test_ambiguity_control_launch_northstar_does_not_force_a(self):
        # Ambiguity Control: 'Launch Northstar Lab and introduce the brand'
        brief = ContentBrief(
            brand="Northstar Lab",
            product="Dessert",
            requested_category=RequestedCategory.AUTO,
            business_goal="Launch Northstar Lab and introduce the brand.",
        )
        res = route_category(brief, mode=OperatingMode.INTERACTIVE)
        self.assertFalse(res.resolved)
        self.assertEqual(res.scores["A"], 0)
        self.assertEqual(res.scores["B"], 0)
        self.assertEqual(res.scores["C"], 0)
        self.assertTrue(res.requires_human_selection)

        with self.assertRaises(AutoCategoryAmbiguousError):
            route_category(brief, mode=OperatingMode.AUTONOMOUS)

    def test_auto_ambiguous_interactive_stops_before_creator(self):
        # 7. AUTO ambiguous in Interactive Mode stops before Creator
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="General marketing video",
            product_facts=["It works fast"],
        )
        executor = FakeModelExecutor()
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            operating_mode=OperatingMode.INTERACTIVE,
        )
        self.assertEqual(res.checkpoint, "CATEGORY_ROUTING_DECISION")
        self.assertEqual(res.state.pipeline_stage, PipelineStage.CATEGORY_ROUTING)
        self.assertEqual(res.creator_call_count, 0)
        self.assertEqual(res.critic_call_count, 0)
        self.assertEqual(len(executor.call_history), 0)
        self.assertTrue(res.requires_human_input)

    def test_auto_ambiguous_autonomous_fails_closed(self):
        # 8. AUTO ambiguous in Autonomous Mode fails closed
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="General marketing video",
        )
        executor = FakeModelExecutor()
        with self.assertRaises(AutoCategoryAmbiguousError):
            run_concept_loop(
                raw_brief=brief,
                executor=executor,
                operating_mode=OperatingMode.AUTONOMOUS,
            )


class TestConceptReferences(unittest.TestCase):
    """Tests 9-12: Optional deterministic reference retrieval layer."""

    def test_reference_policy_off_no_retrieval(self):
        # 9. Reference policy OFF -> no retrieval
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.A,
        )
        executor = FakeModelExecutor(default_response=VALID_CREATOR_OUTPUT)
        # Responses: Creator first pass -> VALID_CREATOR_OUTPUT; Critic first pass -> CRITIC_OUTPUT_PASS
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            reference_policy=ReferencePolicy.OFF,
        )
        self.assertEqual(len(res.state.retrieved_references), 0)

    def test_weak_auto_reference_query_returns_empty_list(self):
        # 10. Weak AUTO reference query -> [] is accepted
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.A,
            business_goal="General product promotion",
        )
        executor = FakeModelExecutor(default_response=VALID_CREATOR_OUTPUT)
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            reference_policy=ReferencePolicy.AUTO,
        )
        # Weak match does not force references
        self.assertIsInstance(res.state.retrieved_references, list)

    def test_max_3_references_preserved(self):
        # 11. Max 3 references preserved
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.A,
        )
        executor = FakeModelExecutor(default_response=VALID_CREATOR_OUTPUT)
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            reference_policy=ReferencePolicy.EXPLICIT_QUERY,
            explicit_reference_query="expectation surprise reveal kinetic",
        )
        self.assertLessEqual(len(res.state.retrieved_references), 3)

    def test_returned_references_remain_mechanism_only(self):
        # 12. Returned references remain mechanism-only
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.A,
        )
        executor = FakeModelExecutor(default_response=VALID_CREATOR_OUTPUT)
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            reference_policy=ReferencePolicy.EXPLICIT_QUERY,
            explicit_reference_query="expectation ladder kinetic",
        )
        for ref in res.state.retrieved_references:
            self.assertTrue(ref.authoritative_abstract_mechanism)
            self.assertIsInstance(ref.forbidden_surface_elements, list)
            # No transcript fields exist on RetrievedReference
            self.assertFalse(hasattr(ref, "video_transcript"))


class TestCreatorConceptContract(unittest.TestCase):
    """Tests 13-16: Creator Concept parsing and contracts."""

    def test_exactly_three_concepts_parsed(self):
        # 13. Exactly 3 concepts required
        concepts, rec, drift = parse_creator_concepts(VALID_CREATOR_OUTPUT, locked_cat=LockedCategory.A)
        self.assertEqual(len(concepts), 3)
        self.assertEqual(concepts[0]["concept_id"], "concept_1")
        self.assertEqual(concepts[1]["concept_id"], "concept_2")
        self.assertEqual(concepts[2]["concept_id"], "concept_3")

    def test_invalid_concept_count_fails_closed(self):
        # 14. Invalid concept count fails closed
        two_concepts = """# CONCEPT 1: Only One\nPremise...\n# CONCEPT 2: Only Two\nPremise..."""
        with self.assertRaises(CreatorOutputInvalidError):
            parse_creator_concepts(two_concepts)

        four_concepts = two_concepts + "\n# CONCEPT 3: Three\nPremise...\n# CONCEPT 4: Four\nPremise..."
        with self.assertRaises(CreatorOutputInvalidError):
            parse_creator_concepts(four_concepts)

    def test_creator_recommendation_preserved_separately(self):
        # 15. Creator recommendation preserved separately
        concepts, rec, drift = parse_creator_concepts(VALID_CREATOR_OUTPUT)
        self.assertIsNotNone(rec)
        self.assertIn("Concept 2", rec)

    def test_creator_output_order_preserved(self):
        # 16. Creator output order preserved
        concepts, rec, drift = parse_creator_concepts(VALID_CREATOR_OUTPUT)
        self.assertIn("Feather Drop", concepts[0]["concept_name"])
        self.assertIn("Whisper Beat", concepts[1]["concept_name"])
        self.assertIn("Ice Thaw", concepts[2]["concept_name"])


class TestCriticIndependence(unittest.TestCase):
    """Tests 17-20: Critic independence and intake sanitization."""

    def test_critic_receives_all_three_concepts(self):
        # 17. Critic receives all 3 concepts
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        critic_call = executor.call_history[1]
        critic_prompt = critic_call["prompt"]
        self.assertIn("The Feather Drop", critic_prompt)
        self.assertIn("The Whisper Beat", critic_prompt)
        self.assertIn("The Ice Thaw", critic_prompt)

    def test_critic_does_not_receive_creator_recommendation(self):
        # 18. Critic does not receive Creator recommendation
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        run_concept_loop(raw_brief=brief, executor=executor)
        critic_call = executor.call_history[1]
        critic_prompt = critic_call["prompt"]
        self.assertNotIn("## Recommendation", critic_prompt)
        self.assertNotIn("I recommend Concept 2", critic_prompt)

    def test_critic_receives_original_normalized_brief(self):
        # 19. Critic receives original normalized brief
        brief = ContentBrief(
            brand="BrandX",
            product="ProdY",
            requested_category=RequestedCategory.A,
            audience="Tech enthusiasts",
            product_facts=["Custom silicon"],
            available_assets=["B-roll archive"],
        )
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        run_concept_loop(raw_brief=brief, executor=executor)
        critic_call = executor.call_history[1]
        critic_prompt = critic_call["prompt"]
        self.assertIn("BrandX", critic_prompt)
        self.assertIn("ProdY", critic_prompt)
        self.assertIn("Tech enthusiasts", critic_prompt)
        self.assertIn("Custom silicon", critic_prompt)
        self.assertIn("B-roll archive", critic_prompt)

    def test_critic_concept_order_remains_unchanged(self):
        # 20. Critic concept order remains unchanged
        evals = parse_critic_evaluations(CRITIC_OUTPUT_PASS)
        self.assertEqual([e["concept_id"] for e in evals], ["concept_1", "concept_2", "concept_3"])


class TestCriticVerdictContract(unittest.TestCase):
    def test_gemini_style_analysis_with_footer_is_parsed(self):
        raw = """## Independent audit
Gemini-style prose with detailed scoring and caveats.

### Candidate Concept 1
The hook is structurally sound.
### Candidate Concept 2
The middle needs tightening.
### Candidate Concept 3
The payoff is sound.

<CRITIC_RESULTS>
concept_1|PASS|PASS
concept_2|REVISE|FAIL
concept_3|PASS_WITH_OPTIONAL_OPPORTUNITIES|PASS
</CRITIC_RESULTS>"""
        evals = parse_critic_evaluations(raw, ideation_mode=IdeationMode.DIRECTED)
        self.assertEqual([item["structural_verdict"] for item in evals], ["PASS", "REVISE", "PASS"])
        self.assertEqual([item["core_idea_fidelity"] for item in evals], ["PASS", "FAIL", "PASS"])

    def test_codex_style_footer_is_preferred_over_conflicting_markdown(self):
        raw = """# Concept 1
FINAL VERDICT: REVISE
# Concept 2
FINAL VERDICT: REVISE
# Concept 3
FINAL VERDICT: REVISE
<CRITIC_RESULTS>
concept_1|PASS|N/A
concept_2|PASS|N/A
concept_3|FAIL|N/A
</CRITIC_RESULTS>"""
        evals = parse_critic_evaluations(raw, ideation_mode=IdeationMode.OPEN)
        self.assertEqual([item["structural_verdict"] for item in evals], ["PASS", "PASS", "FAIL"])

    def test_missing_footer_uses_legacy_markdown_fallback(self):
        evals = parse_critic_evaluations(CRITIC_OUTPUT_PASS)
        self.assertEqual(len(evals), 3)
        self.assertEqual(evals[1]["verdict_display"], "PASS WITH OPTIONAL OPPORTUNITIES")

    def test_malformed_footer_fails_closed(self):
        raw = """<CRITIC_RESULTS>
concept_1|PASS|PASS
concept_2|REVISE
concept_3|PASS|PASS
</CRITIC_RESULTS>"""
        with self.assertRaises(CriticOutputInvalidError):
            parse_critic_evaluations(raw, ideation_mode=IdeationMode.DIRECTED)

    def test_duplicate_concept_id_fails_closed(self):
        raw = """<CRITIC_RESULTS>
concept_1|PASS|PASS
concept_1|REVISE|FAIL
concept_3|PASS|PASS
</CRITIC_RESULTS>"""
        with self.assertRaises(CriticOutputInvalidError):
            parse_critic_evaluations(raw, ideation_mode=IdeationMode.DIRECTED)

    def test_unknown_id_and_unsupported_verdict_fail_closed(self):
        invalid_outputs = [
            """<CRITIC_RESULTS>
concept_1|PASS|PASS
concept_2|PASS|PASS
concept_4|PASS|PASS
</CRITIC_RESULTS>""",
            """<CRITIC_RESULTS>
concept_1|APPROVE|PASS
concept_2|PASS|PASS
concept_3|PASS|PASS
</CRITIC_RESULTS>""",
        ]
        for raw in invalid_outputs:
            with self.subTest(raw=raw), self.assertRaises(CriticOutputInvalidError):
                parse_critic_evaluations(raw, ideation_mode=IdeationMode.DIRECTED)

    def test_open_allows_na_but_directed_rejects_it(self):
        raw = """<CRITIC_RESULTS>
concept_1|PASS|N/A
concept_2|PASS|N/A
concept_3|PASS|N/A
</CRITIC_RESULTS>"""
        self.assertEqual(len(parse_critic_evaluations(raw, ideation_mode=IdeationMode.OPEN)), 3)
        with self.assertRaises(CriticOutputInvalidError):
            parse_critic_evaluations(raw, ideation_mode=IdeationMode.DIRECTED)

    def test_successful_repair_does_not_consume_creative_revision_budget(self):
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor(responses={
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": "The explicit decisions are: one passes, two passes, three passes.",
            "CRITIC VERDICT FORMAT REPAIR": """<CRITIC_RESULTS>
concept_1|PASS|N/A
concept_2|PASS|N/A
concept_3|PASS|N/A
</CRITIC_RESULTS>""",
        })
        result = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(result.creator_call_count, 1)
        self.assertEqual(result.critic_call_count, 1)
        self.assertEqual(result.state.concept_loop.iteration_count, 0)
        self.assertIsNone(result.creator_revision)
        self.assertEqual(len(executor.call_history), 3)
        repair_prompt = executor.call_history[2]["prompt"]
        self.assertIn("formatting-only repair", repair_prompt)
        self.assertIn("The explicit decisions are", repair_prompt)

    def test_failed_repair_preserves_existing_error(self):
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor(responses={
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": "Unparseable evaluation.",
            "CRITIC VERDICT FORMAT REPAIR": "still invalid",
        })
        with self.assertRaises(CriticOutputInvalidError):
            run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(len(executor.call_history), 3)


class TestRevisionGating(unittest.TestCase):
    """Tests 21-29: Deterministic revision controller."""

    def test_at_least_one_pass_zero_revisions(self):
        # 21. At least one PASS -> zero revisions
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 1)
        self.assertEqual(res.critic_call_count, 1)
        self.assertEqual(res.state.concept_loop.iteration_count, 0)
        self.assertIsNone(res.creator_revision)

    def test_pass_with_optional_opportunities_zero_revisions(self):
        # 22. PASS + optional opportunities -> zero revisions
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        canned_critic = """# CRITIC EVALUATION: Concept 1
## 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
## 9. OPTIONAL OPPORTUNITIES — 0 TO 3
Explore different camera angle.
## 10. FINAL VERDICT
PASS WITH OPTIONAL OPPORTUNITIES

# CRITIC EVALUATION: Concept 2
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Slow start.
## 10. FINAL VERDICT
REVISE

# CRITIC EVALUATION: Concept 3
## 8. STRUCTURAL PROBLEMS — 0 TO 3
1. Asset missing.
## 10. FINAL VERDICT
REVISE
"""
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": canned_critic,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 1)
        self.assertEqual(res.critic_call_count, 1)
        self.assertEqual(res.state.concept_loop.iteration_count, 0)

    def test_all_revise_triggers_exactly_one_creator_revision(self):
        # 23. All REVISE -> exactly one Creator revision
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CREATOR INTAKE: CONCEPT REVISION": CREATOR_REVISION_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_ALL_REVISE,
        }
        # In this handler, first evaluation call returns all revise, verification returns pass
        call_count = {"critic": 0}
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                call_count["critic"] += 1
                if call_count["critic"] == 1:
                    return CRITIC_OUTPUT_ALL_REVISE
                return CRITIC_OUTPUT_PASS
            return ""

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 2)
        self.assertEqual(res.critic_call_count, 2)
        self.assertEqual(res.state.concept_loop.iteration_count, 1)
        self.assertIsNotNone(res.creator_revision)
        self.assertIsNotNone(res.critic_verification)

    def test_revise_fail_fail_triggers_exactly_one_creator_revision(self):
        # 24. REVISE + FAIL + FAIL -> exactly one Creator revision
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        call_count = {"critic": 0}
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                call_count["critic"] += 1
                if call_count["critic"] == 1:
                    return CRITIC_OUTPUT_MIXED_FAIL
                return CRITIC_OUTPUT_PASS
            return ""

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 2)
        self.assertEqual(res.critic_call_count, 2)

    def test_revision_followed_by_exactly_one_critic_verification(self):
        # 25. Revision followed by exactly one Critic verification
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        call_count = {"critic": 0}
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                call_count["critic"] += 1
                return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(call_count["critic"], 2)

    def test_second_critic_revise_does_not_trigger_revision_two(self):
        # 26. Second Critic REVISE does NOT trigger revision #2
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        call_count = {"creator": 0, "critic": 0}
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                call_count["creator"] += 1
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                call_count["creator"] += 1
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                call_count["critic"] += 1
                return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        # Even though second Critic pass returned ALL REVISE, stop!
        self.assertEqual(call_count["creator"], 2)
        self.assertEqual(call_count["critic"], 2)

    def test_creator_call_count_never_exceeds_two(self):
        # 27. Creator call count never exceeds 2
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        call_count = {"creator": 0}
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE" in prompt:
                call_count["creator"] += 1
                return VALID_CREATOR_OUTPUT if call_count["creator"] == 1 else CREATOR_REVISION_OUTPUT
            return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertLessEqual(res.creator_call_count, 2)

    def test_critic_call_count_never_exceeds_two(self):
        # 28. Critic call count never exceeds 2
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE" in prompt:
                return VALID_CREATOR_OUTPUT
            return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertLessEqual(res.critic_call_count, 2)

    def test_creator_rejection_of_feedback_is_preserved(self):
        # 29. Creator rejection of feedback is preserved
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertIn("CREATOR / CRITIC DISAGREEMENTS", res.decision_package)
        self.assertIn("thermal contrast creates the essential attention hook", res.decision_package)


class TestDecisionPackageStructure(unittest.TestCase):
    """Tests 30-36: Decision Package properties and safeguards."""

    def test_contains_all_three_candidates(self):
        # 30. Contains all three candidates
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertIn("concept_1", pkg)
        self.assertIn("concept_2", pkg)
        self.assertIn("concept_3", pkg)

    def test_creator_recommendation_shown_separately(self):
        # 31. Creator recommendation shown separately
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertIn("## 1. CREATOR RECOMMENDATION", pkg)
        self.assertIn("Concept 2", pkg)

    def test_critic_verdicts_shown_independently(self):
        # 32. Critic verdicts shown independently
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertIn("## 2. CRITIC INDEPENDENT EVALUATION SUMMARY", pkg)
        self.assertIn("PASS", pkg)

    def test_no_orchestrator_generated_winner(self):
        # 33. No Orchestrator-generated winner
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertNotIn("System Winner", pkg)
        self.assertNotIn("Winning Concept", pkg)
        self.assertNotIn("Recommended by System", pkg)

    def test_no_invented_strengths_or_tradeoffs(self):
        # 34. No invented strengths/tradeoffs
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertNotIn("Best for virality", pkg)
        self.assertNotIn("Most likely to convert", pkg)

    def test_provenance_and_assets_remain_separated(self):
        # 35. Provenance and assets remain separated
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        pkg = res.decision_package
        self.assertIn("#### Epistemic Provenance (Truth Status)", pkg)
        self.assertIn("#### Production Asset Inventory", pkg)

    def test_references_are_mechanism_only(self):
        # 36. References are mechanism-only
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(
            raw_brief=brief,
            executor=executor,
            reference_policy=ReferencePolicy.EXPLICIT_QUERY,
            explicit_reference_query="expectation surprise",
        )
        pkg = res.decision_package
        if res.state.retrieved_references:
            self.assertIn("Abstract Mechanism", pkg)
            self.assertIn("Forbidden Surface Elements", pkg)
            self.assertNotIn("video transcript", pkg.lower())


class TestTerminalStateAndScriptIsolation(unittest.TestCase):
    """Tests 37-40: Terminal state invariants and strict exclusion of Script Mode."""

    def test_successful_loop_a_ends_at_awaiting_concept_selection(self):
        # 37. Successful Loop A ends at AWAITING_CONCEPT_SELECTION
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(res.checkpoint, "AWAITING_CONCEPT_SELECTION")

    def test_selected_concept_state_remains_none(self):
        # 38. selected_concept_state remains None
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertIsNone(res.state.selected_concept_state)

    def test_human_selection_selected_concept_id_remains_none(self):
        # 39. human_selection.selected_concept_id remains None
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertIsNone(res.state.human_selection.selected_concept_id)

    def test_no_script_mode_stages_reached(self):
        # 40. No Script Mode stages reached
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        for call in executor.call_history:
            prompt = call["prompt"]
            self.assertNotIn("SCRIPT GENERATION", prompt)
            self.assertNotIn("SCRIPT EVALUATION", prompt)
            self.assertNotIn("LOCKED SELECTED CONCEPT FOUNDATION", prompt)
        forbidden_stages = {
            PipelineStage.SCRIPT_CONTEXT_CHECK,
            PipelineStage.SCRIPT_GENERATION,
            PipelineStage.CRITIC_SCRIPT_EVALUATION,
            PipelineStage.SCRIPT_REVISION,
            PipelineStage.PLACEHOLDER_RESOLUTION,
            PipelineStage.READY_TO_SHOOT,
            PipelineStage.COMPLETED,
        }
        self.assertNotIn(res.state.pipeline_stage, forbidden_stages)


class TestFailClosedInvariants(unittest.TestCase):
    """Tests 41-44: Fail-closed guarantees under malformed output or integrity violations."""

    def test_creator_malformed_output_fails_closed(self):
        # 41. Creator malformed output fails closed
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor(default_response="Random text without structured concepts.")
        with self.assertRaises(CreatorOutputInvalidError):
            run_concept_loop(raw_brief=brief, executor=executor)

    def test_critic_malformed_verdict_fails_closed(self):
        # 42. Critic malformed verdict fails closed
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        canned_bad_critic = """# CRITIC EVALUATION: Concept 1
## 10. FINAL VERDICT
LOOKS AWESOME BRO!
# CRITIC EVALUATION: Concept 2
## 10. FINAL VERDICT
PASS
# CRITIC EVALUATION: Concept 3
## 10. FINAL VERDICT
PASS
"""
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": canned_bad_critic,
        }
        with self.assertRaises(CriticOutputInvalidError):
            run_concept_loop(raw_brief=brief, executor=executor)

    def test_integrity_failure_prevents_all_agent_execution(self):
        # 43. Integrity failure prevents all agent execution
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        with self.assertRaises(IntegrityViolationError):
            run_concept_loop(raw_brief=brief, executor=executor, project_root="nonexistent_invalid_path")
        self.assertEqual(len(executor.call_history), 0)

    def test_unresolved_routing_prevents_all_agent_execution(self):
        # 44. Unresolved routing prevents all agent execution
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="General uninformative goal",
        )
        executor = FakeModelExecutor()
        res = run_concept_loop(raw_brief=brief, executor=executor, operating_mode=OperatingMode.INTERACTIVE)
        self.assertEqual(res.creator_call_count, 0)
        self.assertEqual(res.critic_call_count, 0)
        self.assertEqual(len(executor.call_history), 0)


class TestScenarios(unittest.TestCase):
    """Specific integration test scenarios required by Phase 5 specification."""

    def test_scenario_a_immediate_pass(self):
        # Scenario A — Immediate PASS (3 concepts, Critic: PASS / PASS / REVISE -> No revision)
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        executor.responses = {
            "CREATOR INTAKE: CONCEPT GENERATION": VALID_CREATOR_OUTPUT,
            "CRITIC INTAKE: CONCEPT EVALUATION": CRITIC_OUTPUT_PASS,
        }
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 1)
        self.assertEqual(res.critic_call_count, 1)
        self.assertIsNone(res.creator_revision)
        self.assertEqual(res.checkpoint, "AWAITING_CONCEPT_SELECTION")

    def test_scenario_b_all_structural_failure(self):
        # Scenario B — All Structural Failure (Critic: REVISE / FAIL / REVISE -> 1 revision, 1 verification, stop)
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        critic_calls = 0
        def handler(prompt, sys_prompt):
            nonlocal critic_calls
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                critic_calls += 1
                if critic_calls == 1:
                    return CRITIC_OUTPUT_MIXED_FAIL
                return CRITIC_OUTPUT_PASS

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 2)
        self.assertEqual(res.critic_call_count, 2)
        self.assertEqual(res.state.concept_loop.iteration_count, 1)
        self.assertEqual(res.checkpoint, "AWAITING_CONCEPT_SELECTION")

    def test_scenario_c_persistent_failure(self):
        # Scenario C — Persistent Failure (Initial: all REVISE -> Revision -> Second Critic: all REVISE -> STOP)
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            if "CRITIC INTAKE: CONCEPT EVALUATION" in prompt:
                return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertEqual(res.creator_call_count, 2)
        self.assertEqual(res.critic_call_count, 2)
        self.assertEqual(res.state.concept_loop.iteration_count, 1)
        self.assertEqual(res.checkpoint, "AWAITING_CONCEPT_SELECTION")

    def test_scenario_d_creator_critic_disagreement(self):
        # Scenario D — Creator/Critic Disagreement (Creator revision rejects one Critic rec with rationale -> preserve)
        brief = ContentBrief(brand="Brand", product="Prod", requested_category=RequestedCategory.A)
        executor = FakeModelExecutor()
        def handler(prompt, sys_prompt):
            if "CREATOR INTAKE: CONCEPT GENERATION" in prompt:
                return VALID_CREATOR_OUTPUT
            if "CREATOR INTAKE: CONCEPT REVISION" in prompt:
                return CREATOR_REVISION_OUTPUT
            return CRITIC_OUTPUT_ALL_REVISE

        executor.handler = handler
        res = run_concept_loop(raw_brief=brief, executor=executor)
        self.assertIn("CREATOR / CRITIC DISAGREEMENTS", res.decision_package)
        self.assertIn("REJECT", res.decision_package)

    def test_scenario_e_ambiguous_auto_routing(self):
        # Scenario E — Ambiguous AUTO routing -> no agents called
        brief = ContentBrief(
            brand="Brand",
            product="Prod",
            requested_category=RequestedCategory.AUTO,
            business_goal="Generic promotional video",
        )
        executor = FakeModelExecutor()
        res = run_concept_loop(raw_brief=brief, executor=executor, operating_mode=OperatingMode.INTERACTIVE)
        self.assertEqual(res.checkpoint, "CATEGORY_ROUTING_DECISION")
        self.assertEqual(res.creator_call_count, 0)
        self.assertEqual(res.critic_call_count, 0)
        self.assertEqual(len(executor.call_history), 0)


if __name__ == "__main__":
    unittest.main()
