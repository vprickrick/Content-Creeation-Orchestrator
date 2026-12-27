"""Focused UI Step 3 tests; all model work is faked."""

from __future__ import annotations

import re
import secrets
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from orchestrator.models import PipelineStage, PublicationStatus, ScriptStatus
from orchestrator.session_store import load_session, save_session
from orchestrator.ui import create_app
from orchestrator.ui.operations import OperationManager
from tests.test_ui_presenters import make_state


def runtime_result(state):
    return SimpleNamespace(session_id=state.session_id, current_stage=state.pipeline_stage, state=state)


def submission_id():
    return "step3-" + secrets.token_hex(12)


class TestStep3OperationManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_step3_ops_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_script_operation_uses_selected_profile_and_redirects_to_result(self):
        observed = []

        def executors(profile):
            observed.append(("profile", profile))
            return "creator", "critic"

        def continue_runtime(session_id, **kwargs):
            observed.append((session_id, kwargs["creator_executor"], kwargs["critic_executor"]))
            state = make_state(session_id=session_id, script_kind="structured")
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        manager = OperationManager(
            self.temp_dir, executor_factory=executors,
            script_runtime=continue_runtime,
        )
        op = manager.create(
            kind="CONTINUE_SCRIPT", session_id="session_step3_ops", provider_profile="gemini",
            ideation_mode="DIRECTED", category="C", payload={}, idempotency_key="script-one",
        )
        self.assertTrue(manager.wait())
        saved = manager.get(op.operation_id)
        self.assertEqual(saved.state, "SUCCEEDED")
        self.assertEqual(saved.redirect_path, "/sessions/session_step3_ops/script")
        self.assertEqual(observed, [("profile", "gemini"), ("session_step3_ops", "creator", "critic")])
        self.assertEqual(manager.profile_for_session("session_step3_ops"), "gemini")

    def test_resolution_and_publication_use_existing_runtime_entry_points(self):
        calls = []

        def item_runtime(session_id, item_id, **kwargs):
            calls.append(("item", session_id, item_id, kwargs["resolution"], kwargs["notes"]))
            state = make_state(session_id=session_id)
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        def publication_runtime(session_id, **kwargs):
            calls.append(("publication", session_id, kwargs["human_confirmation"], kwargs["confirmation_notes"]))
            state = make_state(session_id=session_id)
            state.readiness_matrix.publication_status = PublicationStatus.READY_TO_PUBLISH
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        manager = OperationManager(
            self.temp_dir, item_runtime=item_runtime, publication_runtime=publication_runtime,
        )
        manager.create(
            kind="RESOLVE_PUBLICATION_ITEM", session_id="session_resolve", provider_profile="codex",
            ideation_mode="DIRECTED", category="C",
            payload={"item_id": "Claim one", "resolution": "verified", "notes": "Checked"},
            idempotency_key="resolve-one",
        )
        self.assertTrue(manager.wait())
        manager.create(
            kind="CONFIRM_PUBLICATION", session_id="session_publish", provider_profile="codex",
            ideation_mode="DIRECTED", category="C", payload={"notes": "Human approved"},
            idempotency_key="publish-one",
        )
        self.assertTrue(manager.wait())
        self.assertEqual(calls[0], ("item", "session_resolve", "Claim one", "verified", "Checked"))
        self.assertEqual(calls[1], ("publication", "session_publish", True, "Human approved"))


class TestStep3Routes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_step3_routes_"))
        self.calls = []
        self.profiles = []

        def executors(profile):
            self.profiles.append(profile)
            return object(), object()

        def script_runtime(session_id, **kwargs):
            self.calls.append(("continue_script_loop", session_id, kwargs))
            previous = load_session(session_id, directory=kwargs["sessions_dir"])
            state = make_state(session_id=session_id, directed=previous.creative_direction.ideation_mode.value == "DIRECTED")
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        def item_runtime(session_id, item_id, **kwargs):
            self.calls.append(("confirm_publication_item", session_id, item_id, kwargs))
            state = load_session(session_id, directory=kwargs["sessions_dir"])
            state.readiness_matrix.unresolved_factual_claims = [
                item for item in state.readiness_matrix.unresolved_factual_claims if item != item_id
            ]
            for item in state.script_loop.placeholder_resolutions:
                if item.get("item") == item_id:
                    item["is_resolved"] = True
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        def publication_runtime(session_id, **kwargs):
            self.calls.append(("confirm_for_publication", session_id, kwargs))
            state = load_session(session_id, directory=kwargs["sessions_dir"])
            if kwargs["human_confirmation"]:
                state.readiness_matrix.publication_status = PublicationStatus.READY_TO_PUBLISH
            save_session(state, directory=kwargs["sessions_dir"])
            return runtime_result(state)

        self.manager = OperationManager(
            self.temp_dir, executor_factory=executors,
            script_runtime=script_runtime, item_runtime=item_runtime,
            publication_runtime=publication_runtime,
        )
        self.app = create_app(self.temp_dir, testing=True, operation_manager=self.manager)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def save_context_session(self, session_id="session_step3_context"):
        state = make_state(session_id=session_id, script_kind="")
        state.pipeline_stage = PipelineStage.SCRIPT_CONTEXT_CHECK
        save_session(state, directory=self.temp_dir)
        return state

    def csrf(self, path):
        page = self.client.get(path)
        self.assertEqual(page.status_code, 200)
        return re.search(r'name="csrf_token" value="([^"]+)"', page.get_data(as_text=True)).group(1)

    def test_generate_script_uses_persisted_provider_profile(self):
        state = self.save_context_session()
        self.manager._write_profile(state.session_id, "gemini")
        path = f"/sessions/{state.session_id}/direction-selected"
        page = self.client.get(path).get_data(as_text=True)
        self.assertIn("Generate Script", page)
        self.assertIn("continue with Gemini", page)
        token = self.csrf(path)
        response = self.client.post(
            f"/sessions/{state.session_id}/script/generate",
            data={"csrf_token": token, "submission_id": submission_id(), "provider_profile": "codex"},
        )
        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.manager.wait())
        self.assertEqual(self.profiles, ["gemini"])
        self.assertEqual(self.calls[0][0], "continue_script_loop")
        self.assertEqual(load_session(state.session_id, directory=self.temp_dir).pipeline_stage, PipelineStage.READY_TO_SHOOT)

    def test_sandboxed_local_browser_origin_is_accepted_with_valid_csrf(self):
        state = self.save_context_session("session_step3_null_origin")
        self.manager._write_profile(state.session_id, "codex")
        path = f"/sessions/{state.session_id}/direction-selected"
        token = self.csrf(path)
        response = self.client.post(
            f"/sessions/{state.session_id}/script/generate",
            data={"csrf_token": token, "submission_id": submission_id()},
            headers={"Origin": "null"},
        )
        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.manager.wait())

    def test_null_origin_from_non_loopback_client_is_rejected(self):
        state = self.save_context_session("session_step3_remote_null")
        self.manager._write_profile(state.session_id, "codex")
        path = f"/sessions/{state.session_id}/direction-selected"
        token = self.csrf(path)
        response = self.client.post(
            f"/sessions/{state.session_id}/script/generate",
            data={"csrf_token": token, "submission_id": submission_id()},
            headers={"Origin": "null"}, environ_base={"REMOTE_ADDR": "203.0.113.10"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self.calls)

    def test_legacy_session_requires_explicit_profile_choice_then_persists_it(self):
        state = self.save_context_session("session_step3_legacy")
        path = f"/sessions/{state.session_id}/direction-selected"
        page = self.client.get(path).get_data(as_text=True)
        self.assertIn('name="provider_profile"', page)
        token = self.csrf(path)
        self.client.post(
            f"/sessions/{state.session_id}/script/generate",
            data={"csrf_token": token, "submission_id": submission_id(), "provider_profile": "codex"},
        )
        self.assertTrue(self.manager.wait())
        self.assertEqual(self.manager.profile_for_session(state.session_id), "codex")

    def test_final_script_view_shows_authoritative_package(self):
        state = make_state(session_id="session_step3_script", script_kind="structured")
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{state.session_id}/script").get_data(as_text=True)
        for expected in (
            "READY TO SHOOT", "NOT READY FOR PUBLICATION", "Final script", "Critic verdict",
            "Core Idea Fidelity", "Facts &amp; provenance", "Assets", "Readiness &amp; outstanding items",
            "Confirm the test date", "Review publication confirmation",
        ):
            self.assertIn(expected, page)

    def test_direction_script_view_shows_action_required_without_promotion(self):
        state = make_state(session_id="session_step3_direction", script_kind="raw")
        state.pipeline_stage = PipelineStage.PLACEHOLDER_RESOLUTION
        state.readiness_matrix.script_status = ScriptStatus.DIRECTION_SCRIPT
        state.unresolved_issues = ["CORE IDEA FIDELITY: FAIL"]
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{state.session_id}/script").get_data(as_text=True)
        self.assertIn("DIRECTION SCRIPT — ACTION REQUIRED", page)
        self.assertIn("CORE IDEA FIDELITY: FAIL", page)
        self.assertIn("does not automatically promote script readiness", page)
        self.assertNotIn("Review publication confirmation", page)

    def test_raw_script_fallback_is_safely_rendered(self):
        state = make_state(session_id="session_step3_raw", script_kind="raw")
        state.pipeline_stage = PipelineStage.PLACEHOLDER_RESOLUTION
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{state.session_id}/script").get_data(as_text=True)
        self.assertIn("Direction Script", page)
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)

    def test_resolution_action_calls_runtime_and_rejects_forged_item(self):
        state = make_state(session_id="session_step3_resolution")
        save_session(state, directory=self.temp_dir)
        path = f"/sessions/{state.session_id}/script"
        token = self.csrf(path)
        forged = self.client.post(
            f"/sessions/{state.session_id}/readiness/resolve",
            data={"csrf_token": token, "submission_id": submission_id(), "item_id": "Invented item", "resolution": "verified"},
        )
        self.assertEqual(forged.status_code, 400)
        token = self.csrf(path)
        response = self.client.post(
            f"/sessions/{state.session_id}/readiness/resolve",
            data={"csrf_token": token, "submission_id": submission_id(), "item_id": "Confirm the test date",
                  "resolution": "verified", "notes": "Checked source log"},
        )
        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.manager.wait())
        self.assertEqual(self.calls[-1][0], "confirm_publication_item")
        self.assertNotIn("Confirm the test date", load_session(state.session_id, directory=self.temp_dir).readiness_matrix.unresolved_factual_claims)

    def test_publication_requires_explicit_human_confirmation(self):
        state = make_state(session_id="session_step3_publish")
        state.readiness_matrix.unresolved_factual_claims = []
        state.script_loop.placeholder_resolutions = []
        save_session(state, directory=self.temp_dir)
        path = f"/sessions/{state.session_id}/publication"
        before = load_session(state.session_id, directory=self.temp_dir).to_json()
        page = self.client.get(path).get_data(as_text=True)
        self.assertIn("This is a human decision", page)
        self.assertEqual(load_session(state.session_id, directory=self.temp_dir).to_json(), before)
        token = self.csrf(path)
        rejected = self.client.post(
            path, data={"csrf_token": token, "submission_id": submission_id(), "notes": "No checkbox"},
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertFalse(self.calls)
        token = self.csrf(path)
        response = self.client.post(
            path, data={"csrf_token": token, "submission_id": submission_id(),
                        "human_confirmation": "yes", "notes": "Reviewed by producer"},
        )
        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.manager.wait())
        self.assertEqual(self.calls[-1][0], "confirm_for_publication")
        self.assertTrue(self.calls[-1][2]["human_confirmation"])
        self.assertEqual(load_session(state.session_id, directory=self.temp_dir).readiness_matrix.publication_status,
                         PublicationStatus.READY_TO_PUBLISH)

    def test_ready_to_publish_is_rendered_and_confirmation_cannot_repeat(self):
        state = make_state(session_id="session_step3_published")
        state.readiness_matrix.publication_status = PublicationStatus.READY_TO_PUBLISH
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{state.session_id}/script").get_data(as_text=True)
        self.assertIn("READY TO PUBLISH", page)
        response = self.client.get(f"/sessions/{state.session_id}/publication")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith(f"/sessions/{state.session_id}/script"))

    def test_session_resume_maps_every_actionable_stage(self):
        cases = (
            ("category", PipelineStage.CATEGORY_ROUTING, "/category"),
            ("concept", PipelineStage.AWAITING_CONCEPT_SELECTION, "/concepts"),
            ("context", PipelineStage.SCRIPT_CONTEXT_CHECK, "/direction-selected"),
            ("direction", PipelineStage.PLACEHOLDER_RESOLUTION, "/script"),
            ("shoot", PipelineStage.READY_TO_SHOOT, "/script"),
        )
        for suffix, stage, expected in cases:
            with self.subTest(stage=stage):
                state = make_state(session_id=f"session_resume_{suffix}", script_kind="structured")
                state.pipeline_stage = stage
                save_session(state, directory=self.temp_dir)
                response = self.client.get(f"/sessions/{state.session_id}/continue")
                self.assertEqual(response.status_code, 302)
                self.assertTrue(response.headers["Location"].endswith(expected))

    def test_script_operation_page_has_real_state_without_fake_percentage(self):
        state = self.save_context_session("session_step3_progress")
        self.manager._write_profile(state.session_id, "codex")
        token = self.csrf(f"/sessions/{state.session_id}/direction-selected")
        response = self.client.post(
            f"/sessions/{state.session_id}/script/generate",
            data={"csrf_token": token, "submission_id": submission_id()},
        )
        page = self.client.get(response.headers["Location"]).get_data(as_text=True)
        self.assertIn("Generating your script", page)
        self.assertIn("No fake progress percentage", page)
        self.assertNotRegex(page, r"\b\d{1,3}%")
        self.assertTrue(self.manager.wait())


if __name__ == "__main__":
    unittest.main()
