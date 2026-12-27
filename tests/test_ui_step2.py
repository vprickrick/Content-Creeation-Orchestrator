"""Focused UI Step 2 tests; all model work is faked."""

from __future__ import annotations

import re
import secrets
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from orchestrator.brief_normalizer import normalize_content_brief
from orchestrator.models import IdeationMode, PipelineStage
from orchestrator.selection import select_concept
from orchestrator.session_store import load_session, save_session
from orchestrator.ui import create_app
from orchestrator.ui.forms import parse_new_content
from orchestrator.ui.operations import OperationConflictError, OperationManager, is_valid_operation_id
from orchestrator.ui.provider_profiles import build_profile_executors
from tests.test_ui_presenters import make_state


def result(session_id, stage, state=None):
    return SimpleNamespace(session_id=session_id, current_stage=stage, state=state)


class TestStep2FormsAndProfiles(unittest.TestCase):
    def base(self, **updates):
        data = {
            "csrf_token": "x", "submission_id": "submission-one",
            "ideation_mode": "OPEN", "requested_category": "AUTO",
            "provider_profile": "codex", "brand": "Northstar", "product": "Camera",
        }
        data.update(updates)
        return data

    def test_open_form_parses(self):
        parsed = parse_new_content(self.base())
        self.assertEqual(parsed.direction.ideation_mode, IdeationMode.OPEN)

    def test_directed_form_parses_all_direction_fields(self):
        data = self.base(ideation_mode="DIRECTED", core_idea="Use the failed frame",
                         desired_hook="Open on evidence", desired_ending="Keep testing",
                         must_preserve=["Founder voice"], must_avoid=["Final claim"])
        parsed = parse_new_content(data)
        self.assertEqual(parsed.direction.core_idea, "Use the failed frame")
        self.assertEqual(parsed.direction.must_preserve, ["Founder voice"])
        self.assertEqual(parsed.direction.must_avoid, ["Final claim"])

    def test_directed_requires_core_idea(self):
        with self.assertRaisesRegex(ValueError, "core_idea"):
            parse_new_content(self.base(ideation_mode="DIRECTED", core_idea=""))

    def test_repeatable_fields_become_lists(self):
        parsed = parse_new_content(self.base(product_facts=["One", "", "Two"], constraints=["No claim"]))
        self.assertEqual(parsed.brief["product_facts"], ["One", "Two"])
        self.assertEqual(parsed.brief["constraints"], ["No claim"])

    def test_all_categories_map_exactly(self):
        for category in ("AUTO", "A", "B", "C"):
            with self.subTest(category=category):
                parsed = parse_new_content(self.base(requested_category=category))
                self.assertEqual(parsed.brief["requested_category"].value, category)

    def test_unexpected_field_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            parse_new_content(self.base(session_path="../../outside"))

    def test_invalid_profile_rejected(self):
        with self.assertRaisesRegex(ValueError, "profile"):
            parse_new_content(self.base(provider_profile="shell-command"))

    @patch("orchestrator.ui.provider_profiles.GeminiCliExecutor")
    def test_gemini_builds_exact_creator_and_critic(self, executor):
        build_profile_executors("gemini")
        self.assertEqual(executor.call_args_list[0].kwargs["model"], "gemini-3.8-flash-high")
        self.assertEqual(executor.call_args_list[1].kwargs["model"], "gemini-3.1-pro-high")

    @patch("orchestrator.ui.provider_profiles.CodexCliExecutor")
    def test_codex_builds_exact_creator_and_critic(self, executor):
        build_profile_executors("codex")
        self.assertEqual([call.kwargs["model"] for call in executor.call_args_list], ["gpt-5.6-sol", "gpt-5.6-sol"])


class TestOperationManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_ops_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def create_op(self, manager, **changes):
        values = dict(kind="START_SESSION", session_id="session_ops", provider_profile="codex",
                      ideation_mode="OPEN", category="C",
                      payload={"brief": {}, "creative_direction": {}}, idempotency_key="one")
        values.update(changes)
        return manager.create(**values)

    def test_operation_can_queue_and_id_is_allowlisted(self):
        manager = OperationManager(self.temp_dir, start_worker=False)
        op = self.create_op(manager)
        self.assertEqual(op.state, "QUEUED")
        self.assertTrue(is_valid_operation_id(op.operation_id))

    def test_operation_transitions_running_to_succeeded(self):
        observed = []
        def runtime(_brief, **kwargs):
            observed.append(manager.get(op.operation_id).state)
            return result(kwargs["session_id"], PipelineStage.AWAITING_CONCEPT_SELECTION)
        manager = OperationManager(self.temp_dir, executor_factory=lambda _p: (object(), object()), start_runtime=runtime)
        op = self.create_op(manager)
        self.assertTrue(manager.wait())
        self.assertEqual(observed, ["RUNNING"])
        self.assertEqual(manager.get(op.operation_id).state, "SUCCEEDED")

    def test_failure_becomes_failed_with_safe_message(self):
        def runtime(*_args, **_kwargs):
            raise RuntimeError("private trace")
        manager = OperationManager(self.temp_dir, executor_factory=lambda _p: (object(), object()), start_runtime=runtime)
        op = self.create_op(manager)
        manager.wait()
        saved = manager.get(op.operation_id)
        self.assertEqual(saved.state, "FAILED")
        self.assertNotIn("private trace", saved.error_message)
        self.assertIn("RuntimeError", saved.debug_detail)

    def test_duplicate_submission_returns_same_operation(self):
        manager = OperationManager(self.temp_dir, start_worker=False)
        first = self.create_op(manager)
        second = self.create_op(manager)
        self.assertEqual(first.operation_id, second.operation_id)

    def test_same_session_cannot_mutate_concurrently(self):
        manager = OperationManager(self.temp_dir, start_worker=False)
        self.create_op(manager)
        with self.assertRaises(OperationConflictError):
            self.create_op(manager, idempotency_key="two", kind="SELECT_CONCEPT")

    def test_different_sessions_share_one_serial_queue(self):
        manager = OperationManager(self.temp_dir, start_worker=False)
        self.create_op(manager)
        other = self.create_op(manager, idempotency_key="two", session_id="session_other")
        self.assertEqual(other.state, "QUEUED")

    def test_interrupted_operation_is_recoverable_after_restart(self):
        manager = OperationManager(self.temp_dir, start_worker=False)
        op = self.create_op(manager)
        reloaded = OperationManager(self.temp_dir, start_worker=False)
        self.assertEqual(reloaded.get(op.operation_id).state, "FAILED")
        self.assertIn("restarted", reloaded.get(op.operation_id).error_message)


class TestStep2Routes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_step2_"))
        self.calls = []

        def start_runtime(brief, **kwargs):
            self.calls.append(("start_session", brief, kwargs))
            directed = kwargs["creative_direction"].ideation_mode == IdeationMode.DIRECTED
            state = make_state(session_id=kwargs["session_id"], directed=directed, selected=False, script_kind="")
            state.content_brief = normalize_content_brief(brief)
            state.creative_direction = kwargs["creative_direction"]
            state.pipeline_stage = (PipelineStage.CATEGORY_ROUTING if state.content_brief.business_goal == "ambiguous"
                                    else PipelineStage.AWAITING_CONCEPT_SELECTION)
            save_session(state, directory=kwargs["sessions_dir"])
            return result(state.session_id, state.pipeline_stage, state)

        def category_runtime(session_id, category, **kwargs):
            self.calls.append(("submit_category_selection", session_id, category, kwargs))
            state = load_session(session_id, directory=kwargs["sessions_dir"])
            state.content_brief.requested_category = category
            state.content_brief.locked_category = category
            state.pipeline_stage = PipelineStage.AWAITING_CONCEPT_SELECTION
            save_session(state, directory=kwargs["sessions_dir"])
            return result(session_id, state.pipeline_stage, state)

        def selection_runtime(session_id, concept_id, **kwargs):
            self.calls.append(("submit_concept_selection", session_id, concept_id, kwargs))
            state = load_session(session_id, directory=kwargs["sessions_dir"])
            state, _ = select_concept(state, concept_id)
            save_session(state, directory=kwargs["sessions_dir"])
            return result(session_id, state.pipeline_stage, state)

        self.manager = OperationManager(
            self.temp_dir, executor_factory=lambda _profile: (object(), object()),
            start_runtime=start_runtime, category_runtime=category_runtime,
            selection_runtime=selection_runtime,
        )
        self.app = create_app(self.temp_dir, testing=True, operation_manager=self.manager)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def csrf(self, path="/new"):
        page = self.client.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

    def form(self, **updates):
        data = {"csrf_token": self.csrf(), "submission_id": secrets_id(),
                "ideation_mode": "OPEN", "requested_category": "C", "provider_profile": "codex",
                "brand": "Northstar", "product": "Camera", "business_goal": "Build trust"}
        data.update(updates)
        return data

    def submit_and_wait(self, **updates):
        response = self.client.post("/new", data=self.form(**updates))
        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.manager.wait())
        return response.headers["Location"]

    def session_id(self):
        return next(path.stem for path in self.temp_dir.glob("session_*.json"))

    def test_new_content_route_loads_and_nav_is_active(self):
        page = self.client.get("/new").get_data(as_text=True)
        self.assertIn("Shape the creative brief", page)
        self.assertIn('aria-current="page">New Content', page)

    def test_repeatable_inputs_have_programmatic_names(self):
        page = self.client.get("/new").get_data(as_text=True)
        self.assertIn('name="product_facts" value="" aria-label="Product Facts item 1"', page)
        self.assertIn('name="constraints" value="" aria-label="Constraints item 1"', page)

    def test_open_submission_calls_runtime_not_cli(self):
        self.submit_and_wait()
        self.assertEqual(self.calls[0][0], "start_session")
        self.assertEqual(self.calls[0][2]["creative_direction"].ideation_mode, IdeationMode.OPEN)

    def test_directed_submission_preserves_direction(self):
        self.submit_and_wait(ideation_mode="DIRECTED", core_idea="Investigate the failed frame",
                             must_preserve=["Founder voice"], desired_hook="Show evidence",
                             desired_ending="Keep testing", must_avoid=["Final claim"])
        direction = self.calls[0][2]["creative_direction"]
        self.assertEqual(direction.core_idea, "Investigate the failed frame")
        self.assertEqual(direction.must_preserve, ["Founder voice"])

    def test_directed_missing_core_idea_is_inline_error(self):
        response = self.client.post("/new", data=self.form(ideation_mode="DIRECTED", core_idea=""))
        self.assertEqual(response.status_code, 422)
        self.assertIn(b"Core Idea is required", response.data)
        self.assertFalse(self.calls)

    def test_repeatable_lists_reach_runtime(self):
        self.submit_and_wait(product_facts=["One", "Two"], available_assets=["Camera"], constraints=["No claim"])
        brief = self.calls[0][1]
        self.assertEqual(brief["product_facts"], ["One", "Two"])
        self.assertEqual(brief["available_assets"], ["Camera"])

    def test_no_api_keys_or_credentials_exposed(self):
        page = self.client.get("/new").get_data(as_text=True).lower()
        self.assertNotIn("api key", page)
        self.assertNotIn("password", page)
        self.assertIn("gemini cli", page)

    def test_confident_route_reaches_concept_checkpoint(self):
        self.submit_and_wait()
        response = self.client.get(f"/sessions/{self.session_id()}/concepts")
        self.assertEqual(response.status_code, 200)

    def test_ambiguous_auto_reaches_category_checkpoint(self):
        self.submit_and_wait(requested_category="AUTO", business_goal="ambiguous")
        response = self.client.get(f"/sessions/{self.session_id()}/category")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"more than one reasonable", response.data)

    def test_category_selection_calls_runtime_and_preserves_directed_state(self):
        self.submit_and_wait(ideation_mode="DIRECTED", core_idea="Keep this exact idea",
                             requested_category="AUTO", business_goal="ambiguous")
        sid = self.session_id()
        token = self.csrf(f"/sessions/{sid}/category")
        response = self.client.post(f"/sessions/{sid}/category", data={"csrf_token": token,
                              "submission_id": secrets_id(), "category": "C"})
        self.assertEqual(response.status_code, 303)
        self.manager.wait()
        self.assertEqual(self.calls[-1][0], "submit_category_selection")
        self.assertEqual(load_session(sid, directory=self.temp_dir).creative_direction.core_idea, "Keep this exact idea")

    def test_concept_cards_use_persisted_state_and_directed_label(self):
        self.submit_and_wait(ideation_mode="DIRECTED", core_idea="Exact idea")
        page = self.client.get(f"/sessions/{self.session_id()}/concepts").get_data(as_text=True)
        self.assertIn("Execution 1", page)
        self.assertIn("The Open Test", page)
        self.assertNotIn("checked", page)

    def test_full_persisted_concept_text_is_available_without_reparsing(self):
        self.submit_and_wait()
        sid = self.session_id()
        state = load_session(sid, directory=self.temp_dir)
        state.concept_loop.creator_concepts[0]["raw_text"] = "## Exact model concept\n\nOriginal persisted language."
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{sid}/concepts").get_data(as_text=True)
        self.assertIn("Read the full persisted concept", page)
        self.assertIn("Exact model concept", page)

    def test_invalid_concept_id_rejected_before_runtime(self):
        self.submit_and_wait()
        sid = self.session_id()
        token = self.csrf(f"/sessions/{sid}/concepts")
        before = len(self.calls)
        response = self.client.post(f"/sessions/{sid}/concepts/confirm",
                                    data={"csrf_token": token, "concept_id": "concept_999"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(self.calls), before)

    def test_selection_calls_runtime_and_stops_at_script_context_check(self):
        self.submit_and_wait()
        sid = self.session_id()
        token = self.csrf(f"/sessions/{sid}/concepts")
        confirm = self.client.post(f"/sessions/{sid}/concepts/confirm",
                                   data={"csrf_token": token, "concept_id": "concept_1"})
        confirm_html = confirm.get_data(as_text=True)
        confirm_token = re.search(r'name="csrf_token" value="([^"]+)"', confirm_html).group(1)
        response = self.client.post(f"/sessions/{sid}/concepts/select", data={"csrf_token": confirm_token,
                                    "submission_id": secrets_id(), "concept_id": "concept_1"})
        self.assertEqual(response.status_code, 303)
        self.manager.wait()
        self.assertEqual(self.calls[-1][0], "submit_concept_selection")
        self.assertEqual(load_session(sid, directory=self.temp_dir).pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        page = self.client.get(f"/sessions/{sid}/direction-selected").get_data(as_text=True)
        self.assertIn("Generate Script", page)
        self.assertIn(f'/sessions/{sid}/script/generate', page)
        self.assertNotIn("Coming in next step", page)
        self.assertFalse(any(call[0] == "continue_script_loop" for call in self.calls))

    def test_missing_csrf_rejected(self):
        response = self.client.post("/new", data={"brand": "A", "product": "B"})
        self.assertEqual(response.status_code, 403)

    def test_cross_origin_post_rejected(self):
        data = self.form()
        response = self.client.post("/new", data=data, headers={"Origin": "https://evil.example"})
        self.assertEqual(response.status_code, 403)

    def test_invalid_session_and_operation_ids_rejected(self):
        self.assertEqual(self.client.get("/sessions/bad.path/concepts").status_code, 404)
        self.assertEqual(self.client.get("/operations/not-valid").status_code, 404)

    def test_new_session_appears_in_sessions_and_detail(self):
        self.submit_and_wait()
        sid = self.session_id()
        sessions_page = self.client.get("/sessions").get_data(as_text=True)
        detail = self.client.get(f"/sessions/{sid}")
        self.assertIn(sid, sessions_page)
        self.assertEqual(detail.status_code, 200)

    def test_operation_endpoint_exposes_only_safe_status(self):
        location = self.submit_and_wait()
        op_id = location.rsplit("/", 1)[-1]
        payload = self.client.get(f"/api/operations/{op_id}").get_json()
        self.assertEqual(payload["state"], "SUCCEEDED")
        self.assertNotIn("payload", payload)
        self.assertNotIn("brief", payload)

    def test_operation_page_announces_status_changes(self):
        location = self.submit_and_wait()
        page = self.client.get(location).get_data(as_text=True)
        self.assertIn('data-operation-state role="status" aria-live="polite"', page)
        self.assertIn('data-operation-message role="alert"', page)

    def test_unavailable_summary_is_not_presented_as_authoritative(self):
        self.submit_and_wait()
        sid = self.session_id()
        state = load_session(sid, directory=self.temp_dir)
        state.concept_loop.creator_concepts[0].update({
            "objective": "1. Psychological Objective", "premise": "2. Core Premise",
            "hook_mechanism": "3. Hook Mechanism", "raw_text": "## Exact persisted execution",
        })
        save_session(state, directory=self.temp_dir)
        page = self.client.get(f"/sessions/{sid}/concepts").get_data(as_text=True)
        self.assertIn("Structured summary unavailable", page)
        self.assertNotIn("<dd>2. Core Premise</dd>", page)
        self.assertIn("Exact persisted execution", page)

    def test_success_page_shows_exact_locked_text_when_summary_unavailable(self):
        self.submit_and_wait()
        sid = self.session_id()
        state = load_session(sid, directory=self.temp_dir)
        state.concept_loop.creator_concepts[0].update({
            "premise": "None stated", "hook_mechanism": "None stated",
            "raw_text": "## The exact locked execution\n\nPreserved model language.",
        })
        save_session(state, directory=self.temp_dir)
        token = self.csrf(f"/sessions/{sid}/concepts")
        confirm = self.client.post(f"/sessions/{sid}/concepts/confirm",
                                   data={"csrf_token": token, "concept_id": "concept_1"})
        confirm_html = confirm.get_data(as_text=True)
        self.assertIn("Structured summary unavailable", confirm_html)
        confirm_token = re.search(r'name="csrf_token" value="([^"]+)"', confirm_html).group(1)
        self.client.post(f"/sessions/{sid}/concepts/select", data={"csrf_token": confirm_token,
                         "submission_id": secrets_id(), "concept_id": "concept_1"})
        self.manager.wait()
        page = self.client.get(f"/sessions/{sid}/direction-selected").get_data(as_text=True)
        self.assertIn("The exact locked execution", page)
        self.assertIn("Preserved model language", page)

    def test_legacy_selected_direction_without_raw_text_has_explicit_unavailable_state(self):
        state = make_state(session_id="session_legacy_selected", selected=True, script_kind="")
        state.pipeline_stage = PipelineStage.SCRIPT_CONTEXT_CHECK
        state.selected_concept_state.premise = "Core Premise"
        state.selected_concept_state.hook_mechanism = "Hook Mechanism"
        state.concept_loop.creator_concepts[0].pop("raw_text", None)
        save_session(state, directory=self.temp_dir)
        page = self.client.get("/sessions/session_legacy_selected/direction-selected").get_data(as_text=True)
        self.assertIn("Locked text unavailable", page)
        self.assertIn("does not contain a reviewable structured summary", page)

    def test_forged_posts_cannot_select_unreviewable_candidate(self):
        self.submit_and_wait()
        sid = self.session_id()
        state = load_session(sid, directory=self.temp_dir)
        state.concept_loop.creator_concepts[0].update({
            "objective": "1. Psychological Objective", "premise": "2. Core Premise",
            "hook_mechanism": "3. Hook Mechanism",
        })
        state.concept_loop.creator_concepts[0].pop("raw_text", None)
        save_session(state, directory=self.temp_dir)
        token = self.csrf(f"/sessions/{sid}/concepts")
        confirm = self.client.post(f"/sessions/{sid}/concepts/confirm",
                                   data={"csrf_token": token, "concept_id": "concept_1"})
        self.assertEqual(confirm.status_code, 409)
        token = self.csrf(f"/sessions/{sid}/concepts")
        selected = self.client.post(f"/sessions/{sid}/concepts/select", data={
            "csrf_token": token, "submission_id": secrets_id(), "concept_id": "concept_1",
        })
        self.assertEqual(selected.status_code, 409)
        self.assertEqual(load_session(sid, directory=self.temp_dir).pipeline_stage,
                         PipelineStage.AWAITING_CONCEPT_SELECTION)


def secrets_id():
    return "submission-" + secrets.token_hex(12)


if __name__ == "__main__":
    unittest.main()
