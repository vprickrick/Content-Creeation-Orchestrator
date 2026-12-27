"""Focused regression coverage for the human-controlled script loop."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.models import OrchestratorState, PipelineStage, PublicationStatus, ScriptStatus
from orchestrator.script_pipeline import approve_script_iteration, run_script_loop, run_script_revision
from orchestrator.session_store import save_session
from orchestrator.ui.app import create_app
from orchestrator.ui.operations import OperationManager
from tests.test_script_pipeline import CLEAN_CREATOR_SCRIPT, SequentialExecutor, create_sample_script_entry_state


CRITIC_REVISE_SCORED = """# Script evaluation
## CREATIVE EFFECTIVENESS: 6.4/10
## TECHNICAL / PRODUCTION INTEGRITY: 9.1/10
## STRONGEST PARTS
- The proof is concrete.
## CREATIVE PROBLEMS AND VIEWER PSYCHOLOGY
- The middle releases tension too early.
## REVISION DIRECTION
- Preserve the hook while delaying the answer.
## TECHNICAL / PRODUCTION ISSUES
None identified.
## REFERENCE EXECUTION
The proof progression is present but compressed.
## STRUCTURAL VERDICT
REVISE
<SCRIPT_CRITIC_RESULT>
REVISE|N/A|6.4|9.1
</SCRIPT_CRITIC_RESULT>"""

CRITIC_PASS_SCORED = CRITIC_REVISE_SCORED.replace(
    "REVISE|N/A|6.4|9.1", "PASS|N/A|8.6|9.1"
).replace("## CREATIVE EFFECTIVENESS: 6.4/10", "## CREATIVE EFFECTIVENESS: 8.6/10")


class TestHumanControlledScriptLoop(unittest.TestCase):
    def test_critic_revise_never_triggers_an_automatic_creator_call(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED])
        result = run_script_loop(create_sample_script_entry_state(), executor)
        self.assertEqual(result.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)
        self.assertEqual(len(executor.call_history), 2)
        self.assertEqual(len(result.state.script_loop.iterations), 1)
        self.assertEqual(result.critic_evaluation["creative_effectiveness_score"], 6.4)

    def test_human_revision_feedback_has_priority_and_history_is_preserved(self):
        revised_script = CLEAN_CREATOR_SCRIPT.replace("On screen super", "Open on a tighter visual. On screen super")
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED,
            revised_script, CRITIC_PASS_SCORED,
        ])
        initial = run_script_loop(create_sample_script_entry_state(), executor)
        revised = run_script_revision(
            initial.state,
            executor,
            user_feedback="Keep the original ending, but make the opening more visual.",
        )
        self.assertEqual(revised.state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)
        self.assertEqual(len(revised.state.script_loop.iterations), 2)
        self.assertEqual(revised.state.script_loop.iterations[0].creator_script["raw_text"], CLEAN_CREATOR_SCRIPT)
        self.assertEqual(revised.state.script_loop.iterations[1].user_feedback, "Keep the original ending, but make the opening more visual.")
        revision_prompt = executor.call_history[2]["prompt"]
        self.assertIn("Latest human feedback", revision_prompt)
        self.assertIn("Human feedback overrides Critic advice", revision_prompt)
        self.assertIn("Hard factual, provenance, and asset truth constraints", revision_prompt)

    def test_multiple_revisions_have_no_automatic_budget_cap(self):
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED,
            CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED,
            CLEAN_CREATOR_SCRIPT, CRITIC_PASS_SCORED,
        ])
        result = run_script_loop(create_sample_script_entry_state(), executor)
        result = run_script_revision(result.state, executor, user_feedback="Round one")
        result = run_script_revision(result.state, executor, user_feedback="Round two")
        self.assertEqual([item.version for item in result.state.script_loop.iterations], [1, 2, 3])
        self.assertEqual(result.state.script_loop.iteration_count, 2)
        self.assertIsNone(result.state.script_loop.max_iterations)

    def test_approval_ends_creative_loop_but_publication_stays_human_controlled(self):
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED])
        review = run_script_loop(create_sample_script_entry_state(), executor)
        approved = approve_script_iteration(review.state)
        self.assertEqual(approved.state.pipeline_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(approved.state.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(approved.state.readiness_matrix.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(approved.state.script_loop.approved_version, 1)

    def test_iteration_history_round_trips_through_session_schema(self):
        executor = SequentialExecutor([
            CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED,
            CLEAN_CREATOR_SCRIPT, CRITIC_PASS_SCORED,
        ])
        initial = run_script_loop(create_sample_script_entry_state(), executor)
        revised = run_script_revision(initial.state, executor, user_feedback="Tighten the middle")
        restored = OrchestratorState.from_json(revised.state.to_json())
        self.assertEqual(len(restored.script_loop.iterations), 2)
        self.assertEqual(restored.script_loop.iterations[-1].user_feedback, "Tighten the middle")
        self.assertEqual(restored.pipeline_stage, PipelineStage.SCRIPT_REVIEW)


class TestHumanScriptReviewUi(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="human_script_review_ui_"))
        executor = SequentialExecutor([CLEAN_CREATOR_SCRIPT, CRITIC_REVISE_SCORED])
        self.state = run_script_loop(create_sample_script_entry_state(), executor).state
        save_session(self.state, directory=self.directory)
        self.manager = OperationManager(self.directory, start_worker=False)
        self.app = create_app(self.directory, testing=True, operation_manager=self.manager)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_review_page_exposes_explicit_approval_and_revision_controls(self):
        response = self.client.get(f"/sessions/{self.state.session_id}/script")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Approve script", response.data)
        self.assertIn(b"Request revision", response.data)
        self.assertIn(b"Creative effectiveness", response.data)
        self.assertIn(b"6.4/10", response.data)


if __name__ == "__main__":
    unittest.main()
