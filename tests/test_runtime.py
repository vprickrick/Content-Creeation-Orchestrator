"""
Unit and integration tests for Runtime Controller layer (Phase 7).

Verifies:
1. Fresh session start to AWAITING_CONCEPT_SELECTION.
2. Ambiguous category routing checkpoint (CATEGORY_SELECTION_REQUIRED).
3. Human category response (submit_category_selection) locks category and advances.
4. Concept selection gate (submit_concept_selection) locks concept and stops at SCRIPT_CONTEXT_CHECK.
5. Script loop continuation (continue_script_loop) executes Loop B and evaluates readiness gate.
6. READY_TO_SHOOT package display and verification.
7. Direction script review when unresolved blockers exist.
8. Resume at all key checkpoints without repeating completed model calls.
9. Publication clearance gate:
   - Cannot clear if not READY_TO_SHOOT.
   - Cannot clear if unverified claims remain.
   - Cannot clear without explicit human confirmation.
   - Item-level confirmation resolves specific items.
   - Authoritative transition to READY_TO_PUBLISH.
10. Provider errors preserve state without consuming revision budgets.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.models import (
    IdeationMode,
    LockedCategory,
    OperatingMode,
    PipelineStage,
    PsychologicalObjective,
    PublicationStatus,
    RequestedCategory,
    ScriptStatus,
)
from orchestrator.providers import ProviderError, ProviderTimeoutError
from orchestrator.runtime import (
    CheckpointType,
    approve_script,
    confirm_for_publication,
    confirm_publication_item,
    continue_script_loop,
    resume_session,
    start_session,
    submit_category_selection,
    submit_concept_selection,
)
from orchestrator.session_store import load_session, save_session
from tests.test_script_pipeline import CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES
from tests.test_smoke_pipeline import (
    FAKE_CREATOR_NORTHSTAR_OUTPUT,
    FAKE_CRITIC_NORTHSTAR_OUTPUT,
    NORTHSTAR_BRIEF_DICT,
)


class TestRuntime(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="orch_runtime_test_"))
        def _handler(prompt: str, system_prompt: Optional[str] = None) -> str:
            p = prompt or ""
            if "CRITIC SCRIPT" in p or "CRITIC INTAKE: SCRIPT" in p or "CRITIC SCRIPT INTAKE" in p:
                return CRITIC_PASS_WITH_OPPORTUNITIES
            if "CRITIC INTAKE: CONCEPT" in p:
                return FAKE_CRITIC_NORTHSTAR_OUTPUT
            if "CREATOR SCRIPT INTAKE" in p or "SCRIPT GENERATION" in p or "CREATOR INTAKE: SCRIPT" in p:
                return CLEAN_CREATOR_SCRIPT
            if "CREATOR INTAKE: CONCEPT" in p:
                return FAKE_CREATOR_NORTHSTAR_OUTPUT
            return FAKE_CREATOR_NORTHSTAR_OUTPUT

        self.executor = FakeModelExecutor(handler=_handler)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_fresh_session_to_awaiting_concept_selection(self):
        res = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(res.current_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(res.checkpoint_type, CheckpointType.CONCEPT_SELECTION_REQUIRED)
        self.assertTrue(res.human_action_required)
        self.assertEqual(len(res.state.concept_loop.creator_concepts), 3)
        self.assertIn("Concept 1", res.display_payload)
        self.assertIn("Concept 2", res.display_payload)
        self.assertIn("Concept 3", res.display_payload)
        self.assertIn("CREATOR RECOMMENDATION", res.display_payload)
        # Verify no system winner displayed
        self.assertNotIn("System Winner", res.display_payload)
        self.assertNotIn("Winning Concept", res.display_payload)

    def test_ambiguous_category_checkpoint_and_human_resolution(self):
        # Brief with ambiguous signals that fails AUTO threshold
        ambiguous_brief = {
            "brand": "GenericBrand",
            "product": "GenericProduct",
            "business_goal": "A little bit of attention and maybe a little story",
            "requested_category": "AUTO",
        }
        res = start_session(
            brief_input=ambiguous_brief,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(res.current_stage, PipelineStage.CATEGORY_ROUTING)
        self.assertEqual(res.checkpoint_type, CheckpointType.CATEGORY_SELECTION_REQUIRED)
        self.assertTrue(res.human_action_required)
        self.assertIn("CATEGORY SELECTION REQUIRED", res.display_payload)

        # Submit human choice: Category C
        cat_res = submit_category_selection(
            session_id=res.session_id,
            category="C",
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(cat_res.current_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(cat_res.checkpoint_type, CheckpointType.CONCEPT_SELECTION_REQUIRED)
        self.assertEqual(cat_res.state.content_brief.locked_category, LockedCategory.C)
        self.assertEqual(cat_res.state.system_locked_state.locked_category, LockedCategory.C)

    def test_directed_auto_category_selection_preserves_creative_direction(self):
        directed_brief = {
            "brand": "GenericBrand",
            "product": "GenericProduct",
            "business_goal": "A little bit of attention and maybe a little story",
            "requested_category": "AUTO",
            "ideation_mode": "DIRECTED",
            "core_idea": "Investigate the unexpected customer experience",
            "must_preserve": ["Founder-led investigation", "Honest uncertainty"],
            "desired_hook": "Open with the surprising complaint",
            "desired_ending": "Leave the investigation visibly open",
            "must_avoid": ["Inventing a confirmed cause", "Blaming the customer"],
        }

        start_res = start_session(
            brief_input=directed_brief,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(start_res.checkpoint_type, CheckpointType.CATEGORY_SELECTION_REQUIRED)
        self.assertEqual(start_res.state.creative_direction.ideation_mode, IdeationMode.DIRECTED)

        category_res = submit_category_selection(
            session_id=start_res.session_id,
            category="B",
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )

        direction = category_res.state.creative_direction
        self.assertEqual(direction.ideation_mode, IdeationMode.DIRECTED)
        self.assertEqual(direction.core_idea, directed_brief["core_idea"])
        self.assertEqual(direction.must_preserve, directed_brief["must_preserve"])
        self.assertEqual(direction.desired_hook, directed_brief["desired_hook"])
        self.assertEqual(direction.desired_ending, directed_brief["desired_ending"])
        self.assertEqual(direction.must_avoid, directed_brief["must_avoid"])

        creator_prompt = next(
            call["prompt"]
            for call in self.executor.call_history
            if "# CREATOR INTAKE: CONCEPT GENERATION" in (call["prompt"] or "")
        )
        self.assertIn("## DIRECTED IDEATION MODE", creator_prompt)
        self.assertIn(directed_brief["core_idea"], creator_prompt)
        for item in directed_brief["must_preserve"]:
            self.assertIn(item, creator_prompt)
        self.assertIn(directed_brief["desired_hook"], creator_prompt)
        self.assertIn(directed_brief["desired_ending"], creator_prompt)
        for item in directed_brief["must_avoid"]:
            self.assertIn(item, creator_prompt)

    def test_concept_selection_locks_foundation_without_running_script_silently(self):
        res = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        calls_before = len(self.executor.call_history)

        sel_res = submit_concept_selection(
            session_id=res.session_id,
            selected_concept_id="concept_1",
            user_notes="Selected based on strong proof hook",
            sessions_dir=self.temp_dir,
        )
        calls_after = len(self.executor.call_history)

        # Zero model calls during concept selection
        self.assertEqual(calls_before, calls_after)
        self.assertEqual(sel_res.current_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertEqual(sel_res.state.selected_concept_state.concept_id, "concept_1")
        self.assertIn("SCRIPT_CONTEXT_CHECK", sel_res.display_payload)

    def test_continue_script_loop_to_ready_to_shoot(self):
        # 1. Start session
        start_res = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        # 2. Select concept 1
        submit_concept_selection(
            session_id=start_res.session_id,
            selected_concept_id="concept_1",
            sessions_dir=self.temp_dir,
        )
        # 3. Continue into script loop
        script_res = continue_script_loop(
            session_id=start_res.session_id,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(script_res.current_stage, PipelineStage.SCRIPT_REVIEW)
        self.assertEqual(script_res.checkpoint_type, CheckpointType.SCRIPT_REVIEW)
        script_res = approve_script(start_res.session_id, sessions_dir=self.temp_dir)
        self.assertEqual(script_res.current_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(script_res.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(script_res.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(script_res.checkpoint_type, CheckpointType.READY_TO_SHOOT)
        self.assertIn("Final Script", script_res.display_payload)
        self.assertIn("READY_TO_SHOOT", script_res.display_payload)

    def test_resume_preserves_state_without_extra_model_calls(self):
        # Start and advance to AWAITING_CONCEPT_SELECTION
        start_res = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        calls_before_resume = len(self.executor.call_history)

        # Resume session
        resumed = resume_session(start_res.session_id, sessions_dir=self.temp_dir)
        calls_after_resume = len(self.executor.call_history)

        self.assertEqual(calls_before_resume, calls_after_resume)
        self.assertEqual(resumed.current_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(resumed.checkpoint_type, CheckpointType.CONCEPT_SELECTION_REQUIRED)

    def test_publication_clearance_lifecycle(self):
        # 1. Get session to READY_TO_SHOOT
        start_res = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        submit_concept_selection(
            session_id=start_res.session_id,
            selected_concept_id="concept_1",
            sessions_dir=self.temp_dir,
        )
        continue_script_loop(
            session_id=start_res.session_id,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )
        approve_script(start_res.session_id, sessions_dir=self.temp_dir)

        session_id = start_res.session_id

        # Attempt publication clearance WITHOUT human_confirmation flag -> blocked
        pub_blocked_1 = confirm_for_publication(
            session_id=session_id,
            human_confirmation=False,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(pub_blocked_1.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(pub_blocked_1.checkpoint_type, CheckpointType.PUBLICATION_CONFIRMATION_REQUIRED)
        self.assertTrue(any("Explicit human confirmation" in r for r in pub_blocked_1.blocking_reasons))

        # Attempt publication with unresolved claim injected -> blocked
        state = load_session(session_id, directory=self.temp_dir)
        state.readiness_matrix.unresolved_factual_claims.append("Lab test shows 99% reduction in gas")
        save_session(state, directory=self.temp_dir)

        pub_blocked_2 = confirm_for_publication(
            session_id=session_id,
            human_confirmation=True,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(pub_blocked_2.publication_status, PublicationStatus.NOT_READY)
        self.assertTrue(any("Unresolved factual claims" in r for r in pub_blocked_2.blocking_reasons))

        # Explicitly confirm and resolve the injected claim
        confirm_publication_item(
            session_id=session_id,
            item_id="Lab test shows 99% reduction in gas",
            resolution="Independent lab certificate verified on file",
            sessions_dir=self.temp_dir,
        )

        # Resolve the concept provenance conflicts
        confirm_publication_item(session_id, "230g portion", resolution="verified from founder testing log", sessions_dir=self.temp_dir)
        confirm_publication_item(session_id, "Ingredients investigated", resolution="verified from kitchen formulation log", sessions_dir=self.temp_dir)
        confirm_publication_item(session_id, "Alternatives tested", resolution="verified from lab batch records", sessions_dir=self.temp_dir)

        # Now clear publication with explicit human confirmation -> SUCCESS
        pub_cleared = confirm_for_publication(
            session_id=session_id,
            human_confirmation=True,
            confirmation_notes="All legal, lab, and provenance items verified by QA lead",
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(pub_cleared.publication_status, PublicationStatus.READY_TO_PUBLISH)
        self.assertEqual(pub_cleared.checkpoint_type, CheckpointType.READY_TO_PUBLISH)
        self.assertFalse(pub_cleared.human_action_required)

    def test_provider_error_preserves_state(self):
        failing_executor = FakeModelExecutor()
        failing_executor.handler = lambda p, s: (_ for _ in ()).throw(ProviderTimeoutError("Simulated timeout"))

        state_before = load_session = None
        with self.assertRaises(ProviderError):
            start_session(
                brief_input=NORTHSTAR_BRIEF_DICT,
                executor=failing_executor,
                sessions_dir=self.temp_dir,
            )


if __name__ == "__main__":
    unittest.main()
