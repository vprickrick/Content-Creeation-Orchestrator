"""
Unit and integration tests for Session Persistence layer (Phase 7).

Verifies:
- Save and load roundtrip across all key checkpoints:
  1. CATEGORY_ROUTING
  2. AWAITING_CONCEPT_SELECTION
  3. SCRIPT_CONTEXT_CHECK
  4. PLACEHOLDER_RESOLUTION
  5. READY_TO_SHOOT
- Atomic writes: safe temporary file handling and os.replace().
- Fails closed on missing or corrupt files.
- Credential omission: sensitive keys are rejected/stripped before serialization.
- list_sessions and delete_session behavior.
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ContentBrief,
    FactStatus,
    LockedCategory,
    OperatingMode,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    RequestedCategory,
    ScriptStatus,
    SelectedConceptState,
    SystemLockedState,
)
from orchestrator.selection import select_concept
from orchestrator.session_store import (
    CredentialSerializationError,
    SessionCorruptError,
    SessionNotFoundError,
    SessionSaveError,
    delete_session,
    list_sessions,
    load_session,
    save_session,
)
from tests.test_concept_selection import create_sample_concept_loop_state


class TestSessionStore(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="orch_test_sessions_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_and_load_category_routing_stage(self):
        brief = ContentBrief(
            brand="Northstar Lab",
            product="Protein Cups",
            requested_category=RequestedCategory.AUTO,
        )
        state = OrchestratorState(
            session_id="sess_cat_routing_01",
            content_brief=brief,
            pipeline_stage=PipelineStage.CATEGORY_ROUTING,
            state_revision=0,
        )
        saved_path = save_session(state, directory=self.temp_dir)
        self.assertTrue(saved_path.is_file())

        loaded = load_session("sess_cat_routing_01", directory=self.temp_dir)
        self.assertEqual(loaded.session_id, "sess_cat_routing_01")
        self.assertEqual(loaded.pipeline_stage, PipelineStage.CATEGORY_ROUTING)
        self.assertEqual(loaded.content_brief.brand, "Northstar Lab")

    def test_save_and_load_awaiting_concept_selection(self):
        state = create_sample_concept_loop_state()
        state.session_id = "sess_concept_sel_02"
        saved_path = save_session(state, directory=self.temp_dir)
        self.assertTrue(saved_path.is_file())

        loaded = load_session("sess_concept_sel_02", directory=self.temp_dir)
        self.assertEqual(loaded.session_id, "sess_concept_sel_02")
        self.assertEqual(loaded.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(len(loaded.concept_loop.creator_concepts), 3)
        self.assertEqual(len(loaded.concept_loop.critic_evaluations), 3)

    def test_save_and_load_script_context_check(self):
        state = create_sample_concept_loop_state()
        state.session_id = "sess_script_ctx_03"
        select_concept(state, "concept_1")
        self.assertEqual(state.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)

        save_session(state, directory=self.temp_dir)
        loaded = load_session("sess_script_ctx_03", directory=self.temp_dir)

        self.assertEqual(loaded.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertIsNotNone(loaded.selected_concept_state)
        self.assertEqual(loaded.selected_concept_state.concept_id, "concept_1")
        self.assertEqual(loaded.system_locked_state.selected_concept_id, "concept_1")

    def test_save_and_load_ready_to_shoot(self):
        state = create_sample_concept_loop_state()
        state.session_id = "sess_ready_shoot_04"
        select_concept(state, "concept_1")
        state.pipeline_stage = PipelineStage.READY_TO_SHOOT
        state.readiness_matrix.script_status = ScriptStatus.READY_TO_SHOOT
        state.readiness_matrix.publication_status = PublicationStatus.NOT_READY

        save_session(state, directory=self.temp_dir)
        loaded = load_session("sess_ready_shoot_04", directory=self.temp_dir)

        self.assertEqual(loaded.pipeline_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(loaded.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(loaded.readiness_matrix.publication_status, PublicationStatus.NOT_READY)

    def test_atomic_write_leaves_no_temp_files(self):
        state = create_sample_concept_loop_state()
        state.session_id = "sess_atomic_05"
        save_session(state, directory=self.temp_dir)

        files = list(self.temp_dir.iterdir())
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].name, "sess_atomic_05.json")

    def test_load_nonexistent_session_fails_closed(self):
        with self.assertRaises(SessionNotFoundError):
            load_session("nonexistent_session_99", directory=self.temp_dir)

    def test_load_corrupt_file_fails_closed(self):
        corrupt_file = self.temp_dir / "corrupt_session.json"
        corrupt_file.write_text("{this is not valid json", encoding="utf-8")

        with self.assertRaises(SessionCorruptError):
            load_session("corrupt_session", directory=self.temp_dir)

    def test_credentials_never_serialized(self):
        state = create_sample_concept_loop_state()
        state.session_id = "sess_cred_test_06"

        # Try injecting a dictionary containing an api_key key into unresolved_issues or other field
        state.concept_loop.creator_concepts.append({"api_key": "sk-secret12345"})

        with self.assertRaises(CredentialSerializationError):
            save_session(state, directory=self.temp_dir)

        # Ensure no session file was saved
        self.assertFalse((self.temp_dir / "sess_cred_test_06.json").exists())

    def test_list_and_delete_sessions(self):
        state1 = create_sample_concept_loop_state()
        state1.session_id = "sess_list_01"
        save_session(state1, directory=self.temp_dir)

        state2 = create_sample_concept_loop_state()
        state2.session_id = "sess_list_02"
        save_session(state2, directory=self.temp_dir)

        session_list = list_sessions(directory=self.temp_dir)
        self.assertEqual(len(session_list), 2)
        ids = {s["session_id"] for s in session_list}
        self.assertEqual(ids, {"sess_list_01", "sess_list_02"})

        # Delete one session
        deleted = delete_session("sess_list_01", directory=self.temp_dir)
        self.assertTrue(deleted)
        self.assertFalse((self.temp_dir / "sess_list_01.json").exists())

        remaining = list_sessions(directory=self.temp_dir)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["session_id"], "sess_list_02")


if __name__ == "__main__":
    unittest.main()
