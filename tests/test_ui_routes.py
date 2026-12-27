"""Route and launcher tests for UI Step 1."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from orchestrator.cli import build_parser
from orchestrator.session_store import save_session
from orchestrator.ui import create_app
from tests.test_ui_presenters import make_state


class TestUiRoutes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="orchestrator_ui_"))
        self.app = create_app(self.temp_dir, testing=True)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def save_fixture(self, session_id: str, **kwargs) -> Path:
        return save_session(make_state(session_id=session_id, **kwargs), directory=self.temp_dir)

    def test_home_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Content work", response.data)
        self.assertIn(b"Choose the local model profile", response.data)

    def test_sessions_page_loads(self):
        self.save_fixture("session_routes_one")
        response = self.client.get("/sessions")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Saved sessions", response.data)
        self.assertIn(b"Open Session", response.data)

    def test_sessions_are_sorted_newest_first(self):
        older = self.save_fixture("session_older")
        newer = self.save_fixture("session_newer")
        os.utime(older, (1_700_000_000, 1_700_000_000))
        os.utime(newer, (1_800_000_000, 1_800_000_000))
        response = self.client.get("/sessions")
        page = response.get_data(as_text=True)
        self.assertLess(page.index("session_newer"), page.index("session_older"))

    def test_valid_session_opens(self):
        self.save_fixture("session_valid_detail")
        response = self.client.get("/sessions/session_valid_detail")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Northstar", response.data)
        self.assertIn(b"Creative direction", response.data)

    def test_missing_session_returns_safe_404(self):
        response = self.client.get("/sessions/session_missing")
        self.assertEqual(response.status_code, 404)
        self.assertIn(b"not available", response.data)

    def test_invalid_session_id_is_rejected(self):
        response = self.client.get("/sessions/bad.session.id")
        self.assertEqual(response.status_code, 404)

    def test_corrupt_session_does_not_crash_list(self):
        corrupt = self.temp_dir / "session_corrupt.json"
        corrupt.write_text("{not valid json", encoding="utf-8")
        response = self.client.get("/sessions")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"session_corrupt", response.data)
        self.assertIn(b"Session unavailable", response.data)

    def test_open_mode_and_directed_mode_render(self):
        self.save_fixture("session_open", directed=False)
        self.save_fixture("session_directed", directed=True)
        open_page = self.client.get("/sessions/session_open").get_data(as_text=True)
        directed_page = self.client.get("/sessions/session_directed").get_data(as_text=True)
        self.assertIn("Ideation mode", open_page)
        self.assertIn("OPEN", open_page)
        self.assertIn("Investigate the low-light result", directed_page)

    def test_concepts_and_selected_concept_render(self):
        self.save_fixture("session_concepts")
        page = self.client.get("/sessions/session_concepts").get_data(as_text=True)
        self.assertIn("The Open Test", page)
        self.assertIn("Two Frames", page)
        self.assertIn("Selected direction", page)

    def test_structured_script_renders(self):
        self.save_fixture("session_structured", script_kind="structured")
        page = self.client.get("/sessions/session_structured").get_data(as_text=True)
        self.assertIn("Spoken Audio", page)
        self.assertIn("Hold on the failed frame", page)

    def test_raw_script_fallback_is_safe(self):
        self.save_fixture("session_raw", script_kind="raw")
        page = self.client.get("/sessions/session_raw").get_data(as_text=True)
        self.assertIn("Direction Script", page)
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)

    def test_developer_debug_is_collapsed_and_json_escaped(self):
        state = make_state(session_id="session_hostile")
        state.content_brief.brand = "<script>Brand</script>"
        save_session(state, directory=self.temp_dir)
        page = self.client.get("/sessions/session_hostile").get_data(as_text=True)
        self.assertIn('<details class="debug-panel">', page)
        self.assertNotIn('<details class="debug-panel" open', page)
        self.assertNotIn("<script>Brand</script>", page)
        self.assertIn("&lt;script&gt;Brand&lt;/script&gt;", page)

    def test_get_routes_do_not_mutate_session(self):
        path = self.save_fixture("session_immutable")
        before = path.read_bytes()
        self.client.get("/")
        self.client.get("/sessions")
        self.client.get("/sessions/session_immutable")
        self.assertEqual(path.read_bytes(), before)

    def test_security_headers_disallow_external_content(self):
        response = self.client.get("/")
        policy = response.headers["Content-Security-Policy"]
        self.assertIn("default-src 'self'", policy)
        self.assertIn("object-src 'none'", policy)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_launcher_binds_only_localhost(self):
        from orchestrator.ui import __main__ as launcher

        with patch.object(launcher, "serve") as mock_serve:
            launcher.run(port=8877, open_browser=False)
        self.assertEqual(mock_serve.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(mock_serve.call_args.kwargs["port"], 8877)

    def test_existing_cli_parser_remains_available(self):
        parser = build_parser()
        parsed = parser.parse_args(["list"])
        self.assertEqual(parsed.command, "list")


if __name__ == "__main__":
    unittest.main()
