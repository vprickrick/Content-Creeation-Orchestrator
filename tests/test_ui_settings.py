"""Focused tests for machine-local UI settings and provider defaults."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from orchestrator.ui import create_app
from orchestrator.ui.operations import OperationManager
from orchestrator.ui.preferences import (
    UiPreferences,
    UiPreferenceStore,
    default_preferences_path,
    parse_preferences_form,
)
from orchestrator.ui.provider_profiles import build_profile_executors, cli_availability


class TestUiPreferenceStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_settings_"))
        self.path = self.temp_dir / "ui_preferences.json"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_round_trip_persists_only_allowlisted_non_secret_preferences(self):
        expected = UiPreferences(
            default_profile="gemini",
            advanced_enabled=True,
            creator_provider="gemini",
            critic_provider="codex",
        )
        store = UiPreferenceStore(self.path)
        store.save(expected)
        self.assertEqual(store.load(), expected)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(saved),
            {"version", "default_profile", "advanced_enabled", "creator_provider", "critic_provider"},
        )
        self.assertNotIn("key", self.path.read_text(encoding="utf-8").lower())

    def test_corrupt_or_unsupported_preferences_fail_safe_to_defaults(self):
        self.path.write_text('{"default_profile":"shell-command"}', encoding="utf-8")
        loaded = UiPreferenceStore(self.path).load()
        self.assertIn(loaded.default_profile, {"gemini", "codex"})
        self.assertFalse(loaded.advanced_enabled)

    def test_unexpected_or_secret_form_fields_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            parse_preferences_form({
                "default_profile": "codex",
                "creator_provider": "codex",
                "critic_provider": "codex",
                "api_key": "must-not-be-accepted",
            })

    def test_default_path_uses_local_app_data_outside_repository(self):
        local_data = self.temp_dir / "LocalAppData"
        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_data)}):
            resolved = default_preferences_path()
        self.assertTrue(resolved.is_relative_to(local_data))
        self.assertEqual(resolved.name, "ui_preferences.json")


class TestSettingsRoutes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ui_settings_routes_"))
        self.preferences_path = self.temp_dir / "prefs" / "ui_preferences.json"
        self.manager = OperationManager(self.temp_dir, start_worker=False)
        self.app = create_app(
            self.temp_dir,
            testing=True,
            operation_manager=self.manager,
            preferences_path=self.preferences_path,
        )
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def csrf(self, path: str = "/settings") -> str:
        page = self.client.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

    def settings_form(self, **updates):
        data = {
            "csrf_token": self.csrf(),
            "default_profile": "gemini",
            "creator_provider": "gemini",
            "critic_provider": "gemini",
        }
        data.update(updates)
        return data

    @patch("orchestrator.ui.routes.cli_availability")
    def test_settings_page_shows_profiles_models_and_cli_availability(self, availability):
        availability.return_value = {
            "gemini": {"executable": "agy", "available": True},
            "codex": {"executable": "codex", "available": False},
        }
        response = self.client.get("/settings")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn('aria-current="page">Settings', page)
        self.assertIn("gemini-3.8-flash-high", page)
        self.assertIn("gemini-3.1-pro-high", page)
        self.assertIn("gpt-5.6-sol", page)
        self.assertIn("Available", page)
        self.assertIn("Not found", page)

    def test_settings_save_is_csrf_protected_and_round_trips(self):
        self.assertEqual(self.client.post("/settings", data={"default_profile": "codex"}).status_code, 403)
        response = self.client.post(
            "/settings",
            data=self.settings_form(
                advanced_enabled="on",
                creator_provider="gemini",
                critic_provider="codex",
            ),
        )
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["Location"], "/settings?saved=1")
        saved = UiPreferenceStore(self.preferences_path).load()
        self.assertTrue(saved.advanced_enabled)
        self.assertEqual(saved.resolved_profile, "gemini_codex")

    def test_new_content_uses_saved_default_profile(self):
        UiPreferenceStore(self.preferences_path).save(UiPreferences(
            default_profile="gemini",
            creator_provider="gemini",
            critic_provider="gemini",
        ))
        page = self.client.get("/new").get_data(as_text=True)
        self.assertRegex(page, r'name="provider_profile" value="gemini"\s+checked')

    def test_advanced_pair_is_the_default_but_new_content_can_override_once(self):
        UiPreferenceStore(self.preferences_path).save(UiPreferences(
            default_profile="gemini",
            advanced_enabled=True,
            creator_provider="gemini",
            critic_provider="codex",
        ))
        page = self.client.get("/new").get_data(as_text=True)
        self.assertIn("Custom — Gemini Creator + Codex Critic", page)
        self.assertRegex(page, r'name="provider_profile" value="gemini_codex"\s+checked')

        token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
        response = self.client.post("/new", data={
            "csrf_token": token,
            "submission_id": "settings-override-once",
            "ideation_mode": "OPEN",
            "requested_category": "A",
            "provider_profile": "codex",
            "brand": "Northstar",
            "product": "Camera",
        })
        self.assertEqual(response.status_code, 303)
        operation_id = response.headers["Location"].rsplit("/", 1)[-1]
        self.assertEqual(self.manager.get(operation_id).provider_profile, "codex")
        self.assertEqual(UiPreferenceStore(self.preferences_path).load().resolved_profile, "gemini_codex")

    def test_settings_rejects_unexpected_fields_without_writing(self):
        response = self.client.post(
            "/settings",
            data=self.settings_form(secret_token="do-not-store"),
        )
        self.assertEqual(response.status_code, 422)
        self.assertFalse(self.preferences_path.exists())
        self.assertNotIn("do-not-store", response.get_data(as_text=True))


class TestAdvancedExecutorConstruction(unittest.TestCase):
    @patch("orchestrator.ui.provider_profiles.shutil.which")
    def test_cli_availability_checks_each_executable_without_running_it(self, which):
        which.side_effect = lambda executable: "C:/tools/agy.exe" if executable == "agy" else None
        status = cli_availability()
        self.assertTrue(status["gemini"]["available"])
        self.assertFalse(status["codex"]["available"])
        self.assertEqual(which.call_count, 2)

    @patch("orchestrator.ui.provider_profiles.CodexCliExecutor")
    @patch("orchestrator.ui.provider_profiles.GeminiCliExecutor")
    def test_mixed_profile_constructs_roles_explicitly_without_failover(self, gemini_cli, codex):
        creator, critic = build_profile_executors("gemini_codex")
        gemini_cli.assert_called_once_with(model="gemini-3.8-flash-high")
        codex.assert_called_once_with(model="gpt-5.6-sol")
        self.assertIs(creator, gemini_cli.return_value)
        self.assertIs(critic, codex.return_value)


class TestPreferenceGitBoundary(unittest.TestCase):
    def test_repository_ignores_local_preference_fallback(self):
        root = Path(__file__).resolve().parents[1]
        ignore = (root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("sessions/.ui/ui_preferences.json", ignore)


if __name__ == "__main__":
    unittest.main()
