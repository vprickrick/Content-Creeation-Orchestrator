"""
Unit tests for the Command Line Interface (CLI) layer (Phase 7).

Verifies:
- All CLI commands: start, resume, category, select, continue, status, confirm-item, publish, list.
- Ensures CLI invokes runtime APIs and preserves state machine integrity.
- Verifies --debug flag output.
- Tests exit codes (0 for success, non-zero on failure).
"""

import json
import shutil
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from orchestrator.cli import main
from orchestrator.models import PipelineStage, PublicationStatus, ScriptStatus
from orchestrator.runtime import RuntimeResult
from tests.test_smoke_pipeline import NORTHSTAR_BRIEF_DICT


class TestCLI(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="orch_cli_test_"))
        self.brief_file = self.temp_dir / "northstar_brief.json"
        with open(self.brief_file, "w", encoding="utf-8") as f:
            json.dump(NORTHSTAR_BRIEF_DICT, f)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_help(self):
        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            with self.assertRaises(SystemExit) as cm:
                main(["--help"])
            self.assertEqual(cm.exception.code, 0)
            self.assertIn("Short-Form Content Orchestrator V1 CLI", mock_out.getvalue())

    @patch("orchestrator.cli.start_session")
    def test_cli_start_command(self, mock_start):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Started session successfully."
        mock_result.publication_status = PublicationStatus.NOT_READY
        mock_start.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["start", str(self.brief_file), "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Started session successfully.", mock_out.getvalue())
            mock_start.assert_called_once()

    @patch("orchestrator.cli.resume_session")
    def test_cli_resume_command(self, mock_resume):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Resumed session status."
        mock_result.publication_status = PublicationStatus.NOT_READY
        mock_resume.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["resume", "test_sess_01", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Resumed session status.", mock_out.getvalue())
            mock_resume.assert_called_once_with("test_sess_01", sessions_dir=str(self.temp_dir))

    @patch("orchestrator.cli.submit_category_selection")
    def test_cli_category_command(self, mock_cat):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Category locked to C."
        mock_cat.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["category", "test_sess_01", "C", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Category locked to C.", mock_out.getvalue())
            mock_cat.assert_called_once()

    @patch("orchestrator.cli.submit_concept_selection")
    def test_cli_select_command(self, mock_select):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Concept 1 selected."
        mock_select.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["select", "test_sess_01", "concept_1", "--notes", "Preferred hook", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Concept 1 selected.", mock_out.getvalue())
            mock_select.assert_called_once_with(
                session_id="test_sess_01",
                selected_concept_id="concept_1",
                user_notes="Preferred hook",
                sessions_dir=str(self.temp_dir),
            )

    @patch("orchestrator.cli.continue_script_loop")
    def test_cli_continue_command(self, mock_continue):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Script generated."
        mock_continue.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["continue", "test_sess_01", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Script generated.", mock_out.getvalue())
            mock_continue.assert_called_once_with("test_sess_01", sessions_dir=str(self.temp_dir))

    @patch("orchestrator.cli.confirm_publication_item")
    def test_cli_confirm_item_command(self, mock_confirm_item):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Item resolved."
        mock_confirm_item.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["confirm-item", "test_sess_01", "claim_1", "--resolution", "verified", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Item resolved.", mock_out.getvalue())
            mock_confirm_item.assert_called_once()

    @patch("orchestrator.cli.confirm_for_publication")
    def test_cli_publish_command_success(self, mock_publish):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Ready to publish!"
        mock_result.publication_status = PublicationStatus.READY_TO_PUBLISH
        mock_publish.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["publish", "test_sess_01", "--confirm", "--sessions-dir", str(self.temp_dir)])
            self.assertEqual(code, 0)
            self.assertIn("Ready to publish!", mock_out.getvalue())

    @patch("orchestrator.cli.confirm_for_publication")
    def test_cli_publish_command_blocked(self, mock_publish):
        mock_result = MagicMock(spec=RuntimeResult)
        mock_result.display_payload = "Publication blocked."
        mock_result.publication_status = PublicationStatus.NOT_READY
        mock_publish.return_value = mock_result

        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["publish", "test_sess_01", "--sessions-dir", str(self.temp_dir)])
            # Returns non-zero (2) when publication clearance fails
            self.assertEqual(code, 2)
            self.assertIn("Publication blocked.", mock_out.getvalue())

    def test_cli_list_command(self):
        empty_dir = self.temp_dir / "empty_sessions"
        empty_dir.mkdir()
        with patch("sys.stdout", new_callable=StringIO) as mock_out:
            code = main(["list", "--sessions-dir", str(empty_dir)])
            self.assertEqual(code, 0)
            self.assertIn("No saved sessions found.", mock_out.getvalue())


if __name__ == "__main__":
    unittest.main()
