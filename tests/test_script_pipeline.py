"""
Unit and integration tests for Script Pipeline, Revision Controller, Concept Integrity,
Readiness Gating, and Northstar Lab Smoke Scenarios (Phase 6B).
"""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
    FactStatus,
    IdeationMode,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    RequestedCategory,
    RetrievedReference,
    ScriptLoopState,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
)


class SequentialExecutor(FakeModelExecutor):
    """Sequential executor that returns canned responses in order."""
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

from orchestrator.script_pipeline import (
    CriticScriptOutputInvalidError,
    ScriptContextInvalidError,
    SelectedConceptDriftError,
    parse_creator_script,
    parse_critic_script_evaluation,
    approve_script_iteration,
    run_script_loop,
    run_script_revision,
    sanitize_script_for_critic,
    validate_script_loop_entry,
    verify_selected_concept_integrity,
)


def run_initial_and_approve(state: OrchestratorState, executor: SequentialExecutor):
    initial = run_script_loop(state, executor)
    return initial, approve_script_iteration(initial.state)


def create_sample_script_entry_state() -> OrchestratorState:
    """Helper to create an OrchestratorState ready at SCRIPT_CONTEXT_CHECK."""
    brief = ContentBrief(
        brand="Northstar Lab",
        product="High-protein dessert",
        requested_category=RequestedCategory.C,
        locked_category=LockedCategory.C,
        locked_objective=PsychologicalObjective.TRUST,
        product_facts=["A roughly 230g portion caused gas for the founder/user during testing."],
        available_assets=["Product cups can be filmed."],
    )
    selected = SelectedConceptState(
        concept_id="concept_1",
        concept_name="The Comment Investigation",
        primary_category=LockedCategory.C,
        objective=PsychologicalObjective.TRUST,
        premise="Founder investigates uncomfortable gas symptom",
        hook_mechanism="Unexpected directness about customer symptom comment",
        progression=["Read comment", "Review ingredients", "Test adjustment", "Acknowledge progress"],
        selected_amplifiers=["Visual Proof", "Specificity"],
        payoff="Trust through transparency",
        brand_product_integration="Founder in kitchen with formulation cups",
        provenance=[
            ProvenanceItem(claim="A roughly 230g portion caused gas for the founder/user during testing.", fact_status=FactStatus.REAL_SUPPLIED),
            ProvenanceItem(claim='Reenacted comment: "I couldn\'t stop farting."', fact_status=FactStatus.REENACTMENT_HYPOTHETICAL),
        ],
        assets=[
            AssetItem(asset_name="Product cups can be filmed.", asset_status=AssetStatus.ASSET_CONFIRMED),
            AssetItem(asset_name="Comment graphic on screen", asset_status=AssetStatus.NEEDS_CREATION),
        ],
        placeholders=["14-day formulation adjustment cycle"],
    )
    state = OrchestratorState(
        session_id="test_session_6b",
        content_brief=brief,
        operating_mode=OperatingMode.INTERACTIVE,
        pipeline_stage=PipelineStage.SCRIPT_CONTEXT_CHECK,
        selected_concept_state=selected,
        system_locked_state=SystemLockedState(
            brand="Northstar Lab",
            product="High-protein dessert",
            locked_category=LockedCategory.C,
            locked_objective=PsychologicalObjective.TRUST,
            selected_concept_id="concept_1",
            verified_product_facts=["A roughly 230g portion caused gas for the founder/user during testing."],
        ),
        retrieved_references=[
            RetrievedReference(
                reference_id="C2",
                authoritative_abstract_mechanism="Documenting mundane operations with deliberate intentionality.",
                forbidden_surface_elements=["brown boxes", "parchment paper"],
            )
        ],
    )
    return state


CLEAN_CREATOR_SCRIPT = """# SCRIPT GENERATION: THE COMMENT INVESTIGATION
- Concept ID: concept_1
- Primary Category: Category C
- Objective: Trust
- Core Premise: Founder investigates uncomfortable gas symptom
- Hook Mechanism: Reenacted customer comment
- Payoff: We investigate the eating experience instead of pretending the problem does not exist.

### 1. Hook
On screen super: "Reenacted customer comment"
Spoken: "That comment isn't a real customer quote — but the problem behind it was real for me while testing this recipe."

### Spoken Dialogue / VO
Founder: "During formulation testing, a roughly 230g portion caused gas for me. Several ingredients were investigated as possible contributors, including firmware and sensor gain. We explored alternative ingredients, but we do not claim one cause was proven, nor do we claim a full fix."

### On-Screen Text
SUPER: REENACTED COMMENT
SUPER: 230g TESTING PORTION
SUPER: DIGESTION REVIEW

### Visual Actions & Shot Direction
Founder sits at kitchen table with product cups. Displays ingredient review log on tablet.

### Editing Notes
Hold on founder's face during confession; cut to recipe notebook.

### Payoff
We investigate the eating experience instead of pretending the problem does not exist.

### Provenance Notes
REAL / SUPPLIED:
- A roughly 230g portion caused gas for the founder/user during testing.
REENACTMENTS / HYPOTHETICALS:
- Reenacted customer comment: "I tried your camera and couldn't stop farting."
CREATIVE PLACEHOLDERS:
- None
VERIFY BEFORE PUBLISHING:
- None

### Required Assets:
- ASSET CONFIRMED: Product cups can be filmed.
- NEEDS CREATION: Comment graphic on screen
- NEEDS CREATION: Founder talking head in kitchen
"""

CRITIC_PASS_WITH_OPPORTUNITIES = """# CRITIC EVALUATION: SCRIPT
FINAL VERDICT: PASS WITH OPTIONAL OPPORTUNITIES

## STRUCTURAL PROBLEMS
None identified. Pacing and hook directness are strong.

## OPTIONAL OPPORTUNITIES
Simplify the ingredient list in beat 2 so the middle does not become overly technical.
"""

CRITIC_REVISE = """# CRITIC EVALUATION: SCRIPT
FINAL VERDICT: REVISE

## STRUCTURAL PROBLEMS
1. Beat 2 is bloated with excessive technical terminology.
2. The payoff takes too long to arrive; cut middle dialogue by 5 seconds.

## OPTIONAL OPPORTUNITIES
None.
"""

CRITIC_PASS_VERIFICATION = """# CRITIC EVALUATION: SCRIPT VERIFICATION
FINAL VERDICT: PASS

## STRUCTURAL PROBLEMS
None identified. Creator successfully tightened the middle dialogue and removed bloat.

## OPTIONAL OPPORTUNITIES
None.
"""


class TestScriptCriticVerdictContract(unittest.TestCase):
    def test_structured_footer_carries_independent_scores(self):
        raw = """# Script audit
## CREATIVE EFFECTIVENESS: 8.7/10
## TECHNICAL / PRODUCTION INTEGRITY: 9.2/10
<SCRIPT_CRITIC_RESULT>
PASS|N/A|8.7|9.2
</SCRIPT_CRITIC_RESULT>"""
        parsed = parse_critic_script_evaluation(raw, ideation_mode=IdeationMode.OPEN)
        self.assertEqual(parsed["creative_effectiveness_score"], 8.7)
        self.assertEqual(parsed["technical_production_integrity_score"], 9.2)
    def test_structured_footer_is_preferred_over_markdown(self):
        raw = """# Script audit
FINAL VERDICT: REVISE
The detailed human-readable analysis remains available.
<SCRIPT_CRITIC_RESULT>
PASS_WITH_OPTIONAL_OPPORTUNITIES|N/A
</SCRIPT_CRITIC_RESULT>"""
        parsed = parse_critic_script_evaluation(raw, ideation_mode=IdeationMode.OPEN)
        self.assertEqual(parsed["structural_verdict"], "PASS_WITH_OPTIONAL_OPPORTUNITIES")
        self.assertEqual(parsed["core_idea_fidelity"], "N/A")

    def test_missing_footer_uses_legacy_markdown_fallback(self):
        parsed = parse_critic_script_evaluation(CRITIC_PASS_WITH_OPPORTUNITIES)
        self.assertEqual(parsed["structural_verdict"], "PASS_WITH_OPTIONAL_OPPORTUNITIES")

    def test_malformed_or_unsupported_footer_fails_closed_without_legacy_verdict(self):
        invalid_outputs = [
            """<SCRIPT_CRITIC_RESULT>
PASS
</SCRIPT_CRITIC_RESULT>""",
            """<SCRIPT_CRITIC_RESULT>
APPROVE|PASS
</SCRIPT_CRITIC_RESULT>""",
            """<SCRIPT_CRITIC_RESULT>
PASS|N/A
</SCRIPT_CRITIC_RESULT>""",
        ]
        for index, raw in enumerate(invalid_outputs):
            mode = IdeationMode.DIRECTED if index == 2 else IdeationMode.OPEN
            with self.subTest(raw=raw), self.assertRaises(CriticScriptOutputInvalidError):
                parse_critic_script_evaluation(raw, ideation_mode=mode)

    def test_successful_repair_does_not_consume_script_revision_budget(self):
        state = create_sample_script_entry_state()
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT,
            "The script verdict is explicitly a pass, but this layout is unsupported.",
            """<SCRIPT_CRITIC_RESULT>
PASS|N/A
</SCRIPT_CRITIC_RESULT>""",
        ])
        result = run_script_loop(state=state, executor=executor)
        self.assertEqual(result.creator_call_count, 1)
        self.assertEqual(result.critic_call_count, 1)
        self.assertIsNone(result.creator_revision)
        self.assertEqual(len(executor.call_history), 3)
        self.assertIn("formatting-only repair", executor.call_history[2]["prompt"])
        self.assertIn("layout is unsupported", executor.call_history[2]["prompt"])


class TestScriptPipeline(unittest.TestCase):
    def setUp(self):
        self.state = create_sample_script_entry_state()

    # Entry contract tests

    def test_entry_validates_stage_must_be_script_context_check(self):
        self.state.pipeline_stage = PipelineStage.AWAITING_CONCEPT_SELECTION
        with self.assertRaises(ScriptContextInvalidError):
            validate_script_loop_entry(self.state)

    def test_entry_validates_selected_concept_must_exist(self):
        self.state.selected_concept_state = None
        with self.assertRaises(ScriptContextInvalidError):
            validate_script_loop_entry(self.state)

    def test_entry_validates_selected_concept_id_matches_system_locked_state(self):
        self.state.system_locked_state.selected_concept_id = "concept_2"
        with self.assertRaises(ScriptContextInvalidError):
            validate_script_loop_entry(self.state)

    # Part p: script-mode provenance tests (1–5)

    def test_part_p_1_supported_fact_remains_real(self):
        parsed = parse_creator_script(
            CLEAN_CREATOR_SCRIPT,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        real_items = [p for p in parsed["provenance_items"] if p.fact_status == FactStatus.REAL_SUPPLIED]
        self.assertTrue(any("230g portion caused gas" in p.claim for p in real_items))

    def test_part_p_2_creator_invents_number_becomes_verify_before_publishing(self):
        script_with_number = CLEAN_CREATOR_SCRIPT + "\n- We tested 47 recipes."
        parsed = parse_creator_script(
            script_with_number,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        # Parse provenance notes containing invented number
        prov_text = "REAL / SUPPLIED:\n- We tested 47 recipes."
        from orchestrator.production_context import parse_provenance_notes
        prov = parse_provenance_notes(prov_text, brief=self.state.content_brief)
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertIn("We tested 47 recipes.", verify_claims)

    def test_part_p_3_creator_invents_causation_becomes_verify_before_publishing(self):
        prov_text = "REAL / SUPPLIED:\n- Firmware was the reason."
        from orchestrator.production_context import parse_provenance_notes
        prov = parse_provenance_notes(prov_text, brief=self.state.content_brief)
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertIn("Firmware was the reason.", verify_claims)

    def test_part_p_4_reenacted_comment_clearly_framed(self):
        parsed = parse_creator_script(
            CLEAN_CREATOR_SCRIPT,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        reenact_items = [p for p in parsed["provenance_items"] if p.fact_status == FactStatus.REENACTMENT_HYPOTHETICAL]
        self.assertTrue(any("I tried your camera" in p.claim for p in reenact_items))

    def test_part_p_5_creator_tries_to_self_verify_rejected(self):
        prov_text = "REAL / SUPPLIED:\n- 47 batches (verified by creator)"
        from orchestrator.production_context import parse_provenance_notes
        prov = parse_provenance_notes(prov_text, brief=self.state.content_brief)
        real_claims = [p.claim for p in prov["REAL_SUPPLIED"]]
        verify_claims = [p.claim for p in prov["VERIFY_BEFORE_PUBLISHING"]]
        self.assertNotIn("47 batches (verified by creator)", real_claims)
        self.assertIn("47 batches (verified by creator)", verify_claims)

    # Part q: script asset tests (6–8)

    def test_part_q_6_new_talking_head_shot_is_needs_creation(self):
        parsed = parse_creator_script(
            CLEAN_CREATOR_SCRIPT,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        creation_names = [a.asset_name for a in parsed["asset_items"] if a.asset_status == AssetStatus.NEEDS_CREATION]
        self.assertTrue(any("Founder talking head" in n for n in creation_names))

    def test_part_q_7_creator_claims_old_footage_without_support(self):
        assets_text = "Required Assets:\n- ASSET CONFIRMED: 2021 warehouse reaction video.mp4"
        from orchestrator.production_context import parse_asset_inventory
        assets = parse_asset_inventory(assets_text, brief=self.state.content_brief)
        unknown_names = [a.asset_name for a in assets["ASSET_UNKNOWN"]]
        self.assertIn("2021 warehouse reaction video.mp4", unknown_names)
        self.assertTrue(any("ASSET_STATUS_CONFLICT" in c for c in assets["ASSET_CONFLICTS"]))

    def test_part_q_8_confirmed_existing_asset(self):
        parsed = parse_creator_script(
            CLEAN_CREATOR_SCRIPT,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        confirmed_names = [a.asset_name for a in parsed["asset_items"] if a.asset_status == AssetStatus.ASSET_CONFIRMED]
        self.assertIn("Product cups can be filmed.", confirmed_names)

    # Part r: selected concept drift tests (9–12)

    def test_part_r_9_script_keeps_selected_concept(self):
        parsed = parse_creator_script(
            CLEAN_CREATOR_SCRIPT,
            brief=self.state.content_brief,
            selected_concept=self.state.selected_concept_state,
        )
        # Should not raise
        verify_selected_concept_integrity(self.state.selected_concept_state, parsed, CLEAN_CREATOR_SCRIPT)

    def test_part_r_10_creator_explicitly_changes_category(self):
        script_drift = CLEAN_CREATOR_SCRIPT.replace("Primary Category: Category C", "Primary Category: Category A")
        parsed = parse_creator_script(script_drift, brief=self.state.content_brief, selected_concept=self.state.selected_concept_state)
        with self.assertRaises(SelectedConceptDriftError):
            verify_selected_concept_integrity(self.state.selected_concept_state, parsed, script_drift)

    def test_part_r_11_creator_explicitly_switches_concept_id(self):
        script_drift = CLEAN_CREATOR_SCRIPT.replace("Concept ID: concept_1", "Concept ID: concept_2")
        parsed = parse_creator_script(script_drift, brief=self.state.content_brief, selected_concept=self.state.selected_concept_state)
        with self.assertRaises(SelectedConceptDriftError):
            verify_selected_concept_integrity(self.state.selected_concept_state, parsed, script_drift)

    def test_part_r_12_creator_replaces_payoff_with_explicit_changed_foundation(self):
        script_drift = CLEAN_CREATOR_SCRIPT + "\nNote: Changed Foundation: We adopted a completely different concept premise."
        parsed = parse_creator_script(script_drift, brief=self.state.content_brief, selected_concept=self.state.selected_concept_state)
        with self.assertRaises(SelectedConceptDriftError):
            verify_selected_concept_integrity(self.state.selected_concept_state, parsed, script_drift)

    # Part s: revision tests (13–18)

    def test_part_s_13_critic_pass_results_in_zero_revisions(self):
        critic_pass = "FINAL VERDICT: PASS\n## STRUCTURAL PROBLEMS\nNone\n## OPTIONAL OPPORTUNITIES\nNone"
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, critic_pass])
        res = run_script_loop(self.state, executor)
        self.assertEqual(res.creator_call_count, 1)
        self.assertEqual(res.critic_call_count, 1)
        self.assertEqual(res.state.script_loop.iteration_count, 0)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)

    def test_part_s_14_pass_with_optional_opportunities_triggers_zero_revisions(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        res = run_script_loop(self.state, executor)
        self.assertEqual(res.creator_call_count, 1)
        self.assertEqual(res.critic_call_count, 1)
        self.assertEqual(res.state.script_loop.iteration_count, 0)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)

    def test_part_s_15_revise_allows_exactly_one_revision(self):
        revised_script = CLEAN_CREATOR_SCRIPT.replace(
            "Several ingredients were investigated as possible contributors, including firmware and sensor gain.",
            "We investigated possible contributors.",
        )
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT,
            CRITIC_REVISE,
            revised_script,
            CRITIC_PASS_VERIFICATION,
        ])
        initial = run_script_loop(self.state, executor)
        self.assertEqual(initial.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)
        res = run_script_revision(initial.state, executor)
        self.assertEqual(initial.creator_call_count + res.creator_call_count, 2)
        self.assertEqual(initial.critic_call_count + res.critic_call_count, 2)
        self.assertEqual(res.state.script_loop.iteration_count, 1)

    def test_part_s_16_fail_allows_exactly_one_revision(self):
        critic_fail = "FINAL VERDICT: FAIL\n## STRUCTURAL PROBLEMS\nPacing fails.\n## OPTIONAL OPPORTUNITIES\nNone"
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT,
            critic_fail,
            CLEAN_CREATOR_SCRIPT,
            CRITIC_PASS_VERIFICATION,
        ])
        initial = run_script_loop(self.state, executor)
        res = run_script_revision(initial.state, executor)
        self.assertEqual(initial.creator_call_count + res.creator_call_count, 2)
        self.assertEqual(initial.critic_call_count + res.critic_call_count, 2)
        self.assertEqual(res.state.script_loop.iteration_count, 1)

    def test_part_s_17_persistent_revise_stops_after_one_revision(self):
        critic_still_revise = "FINAL VERDICT: REVISE\n## STRUCTURAL PROBLEMS\nStill too long.\n## OPTIONAL OPPORTUNITIES\nNone"
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT,
            CRITIC_REVISE,
            CLEAN_CREATOR_SCRIPT,
            critic_still_revise,
        ])
        initial = run_script_loop(self.state, executor)
        res = run_script_revision(initial.state, executor)
        self.assertEqual(initial.creator_call_count + res.creator_call_count, 2)
        self.assertEqual(initial.critic_call_count + res.critic_call_count, 2)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)

    def test_part_s_18_creator_rejects_critic_suggestion(self):
        creator_rejection_script = CLEAN_CREATOR_SCRIPT + "\n### Feedback Disposition\n- REJECT: Keeping technical ingredient breakdown because specificity is critical for trust."
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT,
            CRITIC_REVISE,
            creator_rejection_script,
            CRITIC_PASS_VERIFICATION,
        ])
        initial = run_script_loop(self.state, executor)
        res = run_script_revision(initial.state, executor, user_feedback="Keep the technical specificity.")
        self.assertEqual(initial.creator_call_count + res.creator_call_count, 2)
        self.assertEqual(initial.critic_call_count + res.critic_call_count, 2)
        self.assertIn("REJECT", res.final_script["raw_text"])
        self.assertEqual(res.state.script_loop.iterations[-1].user_feedback, "Keep the technical specificity.")

    # Part t: readiness tests (19–25)

    def test_part_t_19_structurally_passed_and_no_unresolved_claims_ready_to_shoot(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.READY_TO_SHOOT)

    def test_part_t_20_pass_but_unsupported_number_in_copy_blocks_ready_to_shoot(self):
        script_with_unsupported_number = CLEAN_CREATOR_SCRIPT.replace(
            "During formulation testing, a roughly 230g portion caused gas for me.",
            "We tested 47 recipes during formulation testing, and a roughly 230g portion caused gas.",
        )
        executor = SequentialExecutor([script_with_unsupported_number, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.PLACEHOLDER_RESOLUTION)

    def test_part_t_21_pass_but_unverified_causation_blocks_ready_to_shoot(self):
        script_with_causation = CLEAN_CREATOR_SCRIPT.replace(
            "Several ingredients were investigated as possible contributors, including firmware and sensor gain. We explored alternative ingredients, but we do not claim one cause was proven, nor do we claim a full fix.",
            "Firmware was the reason the camera caused gas.",
        )
        executor = SequentialExecutor([script_with_causation, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.PLACEHOLDER_RESOLUTION)

    def test_part_t_22_pass_plus_reenactment_plus_needs_creation_allows_ready_to_shoot(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)

    def test_part_t_23_needs_creation_assets_do_not_block_ready_to_shoot(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertIn("Comment graphic on screen", res.state.readiness_matrix.needs_creation)

    def test_part_t_24_ready_to_shoot_publication_status_strictly_not_ready(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(res.state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)

    def test_part_t_25_final_critic_revise_results_in_direction_script(self):
        critic_revise = "FINAL VERDICT: REVISE\n## STRUCTURAL PROBLEMS\nPacing fails.\n## OPTIONAL OPPORTUNITIES\nNone"
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, critic_revise, CLEAN_CREATOR_SCRIPT, critic_revise])
        res = run_script_loop(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)

    # Part u: critic independence tests

    def test_part_u_critic_independence(self):
        script_with_self_rating = CLEAN_CREATOR_SCRIPT + "\nCREATOR RECOMMENDATION: Use this script.\nCREATOR SELF-RATING: 10/10 — This version is best."
        sanitized = sanitize_script_for_critic(script_with_self_rating)
        self.assertNotIn("CREATOR RECOMMENDATION", sanitized)
        self.assertNotIn("CREATOR SELF-RATING", sanitized)
        self.assertNotIn("10/10", sanitized)

    # Northstar Lab phase 6b smoke scenarios

    def test_northstar_smoke_scenario_1_clean_script(self):
        """Scenario 1: Clean Script -> PASS WITH OPTIONAL OPPORTUNITIES -> 0 revs -> READY_TO_SHOOT."""
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES])
        initial, res = run_initial_and_approve(self.state, executor)

        self.assertEqual(initial.critic_evaluation["structural_verdict"], "PASS_WITH_OPTIONAL_OPPORTUNITIES")
        self.assertEqual(res.state.script_loop.iteration_count, 0)
        self.assertEqual(initial.creator_call_count, 1)
        self.assertEqual(initial.critic_call_count, 1)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(res.state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.READY_TO_SHOOT)

    def test_northstar_smoke_scenario_2_false_causation_blocked(self):
        """Scenario 2: False Causation -> Critic passes -> Provenance gate blocks -> DIRECTION_SCRIPT."""
        script_false_causation = CLEAN_CREATOR_SCRIPT.replace(
            "Several ingredients were investigated as possible contributors, including firmware and sensor gain. We explored alternative ingredients, but we do not claim one cause was proven, nor do we claim a full fix.",
            "Firmware was the reason the camera caused gas.",
        )
        executor = SequentialExecutor([script_false_causation, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)

        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res.state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.PLACEHOLDER_RESOLUTION)
        self.assertTrue(any("Firmware was the reason" in b for b in res.blocking_reasons))

    def test_northstar_smoke_scenario_3_structural_revision(self):
        """Scenario 3: Bloated script -> REVISE -> Creator revision -> Verification PASS -> READY_TO_SHOOT."""
        bloated_script = CLEAN_CREATOR_SCRIPT + "\n[Bloated technical lecture on fermentation kinetics...]"
        revised_script = CLEAN_CREATOR_SCRIPT
        executor = SequentialExecutor([
            bloated_script,
            CRITIC_REVISE,
            revised_script,
            CRITIC_PASS_VERIFICATION,
        ])
        initial = run_script_loop(self.state, executor)
        revised = run_script_revision(initial.state, executor)
        res = approve_script_iteration(revised.state)

        self.assertEqual(initial.creator_call_count + revised.creator_call_count, 2)
        self.assertEqual(initial.critic_call_count + revised.critic_call_count, 2)
        self.assertEqual(res.state.script_loop.iteration_count, 1)
        self.assertEqual(revised.critic_evaluation["structural_verdict"], "PASS")
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(res.state.pipeline_stage, PipelineStage.READY_TO_SHOOT)

    # Correction 1: required asset readiness tests (a–d)

    def test_asset_readiness_test_a_unknown_optional_asset(self):
        """Test A: Script contains an optional archived clip (ASSET_UNKNOWN) -> still reaches READY_TO_SHOOT."""
        script_with_optional = CLEAN_CREATOR_SCRIPT.replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.\n- NEEDS CREATION: Comment graphic on screen\n- NEEDS CREATION: Founder talking head in kitchen",
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.\n- ASSET UNKNOWN: Archived warehouse b-roll (optional)\n- NEEDS CREATION: Comment graphic on screen\n- NEEDS CREATION: Founder talking head in kitchen",
        )
        executor = SequentialExecutor([script_with_optional, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertIn("Archived warehouse b-roll (optional)", res.state.readiness_matrix.asset_unknown)

    def test_asset_readiness_test_b_required_unknown_asset_no_fallback(self):
        """Test B: Hook requires Existing real customer testimonial video (ASSET_UNKNOWN), no fallback -> DIRECTION_SCRIPT."""
        script_with_required_unknown = CLEAN_CREATOR_SCRIPT.replace(
            "### 1. Hook\nOn screen super: \"Reenacted customer comment\"",
            "### 1. Hook\nHook requires: Existing real customer testimonial video\nOn screen super: \"Customer testimonial video\"",
        ).replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.",
            "### Required Assets:\n- ASSET UNKNOWN: Existing real customer testimonial video\n- ASSET CONFIRMED: Product cups can be filmed.",
        )
        executor = SequentialExecutor([script_with_required_unknown, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertTrue(any("ASSET_UNKNOWN_UNRESOLVED" in b for b in res.blocking_reasons))

    def test_asset_readiness_test_c_required_unknown_asset_with_fallback(self):
        """Test C: Primary option ASSET_UNKNOWN with explicit fallback -> asset gate PASSES (READY_TO_SHOOT)."""
        script_with_fallback = CLEAN_CREATOR_SCRIPT.replace(
            "### 1. Hook\nOn screen super: \"Reenacted customer comment\"",
            "### 1. Hook\nPrimary: Existing real customer testimonial video (if unavailable, use reenacted on-screen comment graphic).\nOn screen super: \"Customer review\"",
        ).replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.",
            "### Required Assets:\n- ASSET UNKNOWN: Existing real customer testimonial video (if unavailable, film a clearly labeled reenacted comment graphic)\n- ASSET CONFIRMED: Product cups can be filmed.",
        )
        executor = SequentialExecutor([script_with_fallback, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)

    def test_asset_readiness_test_d_needs_creation_only(self):
        """Test D: All required shots NEEDS_CREATION -> READY_TO_SHOOT remains possible."""
        script_needs_creation_only = CLEAN_CREATOR_SCRIPT.replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.",
            "### Required Assets:\n- NEEDS CREATION: Product cups in studio shoot",
        )
        executor = SequentialExecutor([script_needs_creation_only, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)

    # Correction 2: required sanitization tests (e–i)

    def test_sanitization_test_e_metadata_self_rating_removed(self):
        """Test E: CREATOR SELF-RATING: 10/10 — this version is best. -> absent from Critic context."""
        raw = CLEAN_CREATOR_SCRIPT + "\nCREATOR SELF-RATING: 10/10 — this version is best."
        sanitized = sanitize_script_for_critic(raw)
        self.assertNotIn("CREATOR SELF-RATING", sanitized)
        self.assertNotIn("10/10", sanitized)

    def test_sanitization_test_f_phrase_inside_dialogue_retained(self):
        """Test F: Same phrase inside dialogue: 'This version is the best one we've made.' -> retained."""
        raw = CLEAN_CREATOR_SCRIPT.replace(
            "Founder: \"During formulation testing,",
            "Founder: \"Honestly, this version is the best one we've made. During formulation testing,",
        )
        sanitized = sanitize_script_for_critic(raw)
        self.assertIn("this version is the best one we've made", sanitized)

    def test_sanitization_test_g_recommend_inside_script_retained(self):
        """Test G: 'recommend' inside script copy: \"I'd recommend eating it chilled.\" -> retained."""
        raw = CLEAN_CREATOR_SCRIPT.replace(
            "Founder: \"During formulation testing,",
            "Founder: \"I'd recommend eating it chilled. During formulation testing,",
        )
        sanitized = sanitize_script_for_critic(raw)
        self.assertIn("I'd recommend eating it chilled.", sanitized)

    def test_sanitization_test_h_creator_recommendation_metadata_removed(self):
        """Test H: CREATOR RECOMMENDATION: Use this version. -> removed."""
        raw = CLEAN_CREATOR_SCRIPT + "\nCREATOR RECOMMENDATION: Use this version."
        sanitized = sanitize_script_for_critic(raw)
        self.assertNotIn("CREATOR RECOMMENDATION", sanitized)

    def test_sanitization_test_i_script_integrity_after_sanitization(self):
        """Test I: Script body text outside metadata is byte/text equivalent before and after sanitization."""
        raw_with_metadata = "CREATOR RECOMMENDATION: Use this version.\nCREATOR SELF-RATING: 9/10\n" + CLEAN_CREATOR_SCRIPT
        sanitized = sanitize_script_for_critic(raw_with_metadata)
        # Verify the entire CLEAN_CREATOR_SCRIPT content is identical
        self.assertEqual(sanitized.strip(), CLEAN_CREATOR_SCRIPT.strip())

    # Northstar Lab asset variants

    def test_northstar_asset_negative_variant_blocked(self):
        """Northstar Lab variant: Script requires 'real customer complaint video' (no fallback) -> DIRECTION_SCRIPT."""
        script_negative = CLEAN_CREATOR_SCRIPT.replace(
            "### 1. Hook\nOn screen super: \"Reenacted customer comment\"",
            "### 1. Hook\nVideo: real customer complaint video (founder plays original recording on phone).",
        ).replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.",
            "### Required Assets:\n- ASSET UNKNOWN: real customer complaint video\n- ASSET CONFIRMED: Product cups can be filmed.",
        )
        executor = SequentialExecutor([script_negative, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertTrue(any("ASSET_UNKNOWN_UNRESOLVED" in b for b in res.blocking_reasons))

    def test_northstar_asset_fallback_variant_allowed(self):
        """Northstar Lab variant: Script requires real complaint video with explicit fallback -> READY_TO_SHOOT."""
        script_fallback = CLEAN_CREATOR_SCRIPT.replace(
            "### 1. Hook\nOn screen super: \"Reenacted customer comment\"",
            "### 1. Hook\nVideo: real customer complaint video (use the already-labelled reenacted comment graphic if real footage is unavailable).",
        ).replace(
            "### Required Assets:\n- ASSET CONFIRMED: Product cups can be filmed.",
            "### Required Assets:\n- ASSET UNKNOWN: real customer complaint video (if unavailable use the already-labelled reenacted comment graphic)\n- ASSET CONFIRMED: Product cups can be filmed.",
        )
        executor = SequentialExecutor([script_fallback, CRITIC_PASS_WITH_OPPORTUNITIES])
        _, res = run_initial_and_approve(self.state, executor)
        self.assertEqual(res.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)


if __name__ == "__main__":
    unittest.main()
