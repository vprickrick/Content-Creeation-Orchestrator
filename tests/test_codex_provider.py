"""
Unit tests for Codex CLI Backup Provider (CodexCliExecutor).

Verifies all 21 contract conditions:
1. codex-cli provider instantiates without API key.
2. model defaults/configures as gpt-5.6-sol.
3. Creator and Critic can be independently configured.
4. subprocess uses shell=False.
5. full prompt is sent via stdin.
6. large prompt never becomes a Windows command argument.
7. --ephemeral is present.
8. --sandbox read-only is present.
9. --skip-git-repo-check is present for isolated directory.
10. subprocess working directory is NOT the orchestrator project.
11. temporary execution directory contains no project content.
12. final response is extracted correctly (prefers -o output file, fallbacks to stdout).
13. stderr progress does not contaminate returned model text.
14. hook: Stop Failed on stderr does not fail an otherwise successful process.
15. non-zero exit fails closed.
16. missing executable fails closed.
17. timeout fails closed.
18. empty output fails closed.
19. existing Gemini CLI behavior remains unchanged.
20. existing HTTP providers remain unchanged.
21. OPEN/DIRECTED behavior remains unchanged.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.brief_normalizer import extract_creative_direction
from orchestrator.models import IdeationMode
from orchestrator.providers import (
    GeminiCliExecutor,
    CodexCliExecutor,
    DualModelExecutor,
    HttpModelExecutor,
    LiveProviderNotConfiguredError,
    ProviderAuthError,
    ProviderEmptyResponseError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    create_model_executor_from_env,
    resolve_executor,
)


class TestCodexCliExecutor(unittest.TestCase):
    """Test suite for CodexCliExecutor backup transport integration."""

    def test_condition_1_instantiates_without_api_key(self):
        """Condition 1: codex-cli provider instantiates without any API keys."""
        with patch("orchestrator.providers.shutil.which", return_value="/mock/npm/codex"):
            executor = CodexCliExecutor(model="gpt-5.6-sol")
            self.assertIsInstance(executor, CodexCliExecutor)
            self.assertEqual(executor.model, "gpt-5.6-sol")

    def test_condition_2_model_defaults_to_gpt_5_6_sol(self):
        """Condition 2: model defaults and configures as gpt-5.6-sol."""
        with patch("orchestrator.providers.shutil.which", return_value="/mock/npm/codex"):
            executor = CodexCliExecutor()
            self.assertEqual(executor.model, "gpt-5.6-sol")

            custom_executor = CodexCliExecutor(model="gpt-5.6-sol-custom")
            self.assertEqual(custom_executor.model, "gpt-5.6-sol-custom")

    def test_condition_3_creator_and_critic_independently_configured(self):
        """Condition 3: Creator and Critic can be independently configured with codex-cli and others."""
        # Both codex-cli
        env_both = {
            "CREATOR_PROVIDER": "codex-cli",
            "CREATOR_MODEL": "gpt-5.6-sol",
            "CRITIC_PROVIDER": "codex-cli",
            "CRITIC_MODEL": "gpt-5.6-sol",
        }
        with patch.dict(os.environ, env_both, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/npm/codex"):
                executor = create_model_executor_from_env()
                self.assertIsInstance(executor, DualModelExecutor)
                self.assertIsInstance(executor.creator_executor, CodexCliExecutor)
                self.assertIsInstance(executor.critic_executor, CodexCliExecutor)
                self.assertEqual(executor.creator_executor.model, "gpt-5.6-sol")
                self.assertEqual(executor.critic_executor.model, "gpt-5.6-sol")

        # Hybrid: Gemini Creator + Codex Critic
        env_hybrid = {
            "CREATOR_PROVIDER": "gemini-cli",
            "CREATOR_MODEL": "gemini-3.8-flash-high",
            "CRITIC_PROVIDER": "codex-cli",
            "CRITIC_MODEL": "gpt-5.6-sol",
        }
        with patch.dict(os.environ, env_hybrid, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/npm/codex"):
                executor2 = create_model_executor_from_env()
                self.assertIsInstance(executor2, DualModelExecutor)
                self.assertIsInstance(executor2.creator_executor, GeminiCliExecutor)
                self.assertIsInstance(executor2.critic_executor, CodexCliExecutor)
                self.assertEqual(executor2.creator_executor.model, "gemini-3.8-flash-high")
                self.assertEqual(executor2.critic_executor.model, "gpt-5.6-sol")

    @patch("subprocess.run")
    def test_condition_4_subprocess_uses_shell_false(self, mock_run):
        """Condition 4: subprocess invocation strictly enforces shell=False."""
        def fake_run(*args, **kwargs):
            self.assertFalse(kwargs.get("shell", True), "Subprocess MUST use shell=False")
            # create output file to simulate successful codex write
            out_file = kwargs.get("cwd") + "/output.txt" if kwargs.get("cwd") else None
            if out_file:
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write("MOCK_RESPONSE")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        res = executor.execute("Task prompt")
        self.assertEqual(res, "MOCK_RESPONSE")

    @patch("subprocess.run")
    def test_condition_5_full_prompt_sent_via_stdin(self, mock_run):
        """Condition 5: full prompt and safety wrapper are sent via stdin (input=...)."""
        captured_kwargs = {}

        def fake_run(*args, **kwargs):
            captured_kwargs.update(kwargs)
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("RESPONSE")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute(prompt="Hello World", system_prompt="System instructions")

        self.assertIn("input", captured_kwargs)
        stdin_input = captured_kwargs["input"]
        self.assertIn("TEXT-ONLY MODEL EXECUTION", stdin_input)
        self.assertIn("System instructions", stdin_input)
        self.assertIn("Hello World", stdin_input)

    @patch("subprocess.run")
    def test_condition_6_large_prompt_never_becomes_command_argument(self, mock_run):
        """Condition 6: large prompt (>20,000 chars) is sent via stdin, not command arguments."""
        captured_args = []

        def fake_run(cmd, *args, **kwargs):
            captured_args.extend(cmd)
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("RESPONSE")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        large_prompt = "A" * 25000
        executor.execute(prompt=large_prompt)

        # Confirm command line arguments do NOT contain the large prompt
        for arg in captured_args:
            self.assertNotIn("AAAAA", arg, "Large prompt leaked into CLI arguments!")
        # Last argument should be '-' indicating stdin prompt reading
        self.assertEqual(captured_args[-1], "-")

    @patch("subprocess.run")
    def test_condition_7_ephemeral_is_present(self, mock_run):
        """Condition 7: --ephemeral is present in command arguments."""
        captured_cmd = []

        def fake_run(cmd, *args, **kwargs):
            captured_cmd.extend(cmd)
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("OK")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute("test")
        self.assertIn("--ephemeral", captured_cmd)

    @patch("subprocess.run")
    def test_condition_8_sandbox_read_only_is_present(self, mock_run):
        """Condition 8: --sandbox read-only is present in command arguments."""
        captured_cmd = []

        def fake_run(cmd, *args, **kwargs):
            captured_cmd.extend(cmd)
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("OK")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute("test")
        self.assertIn("--sandbox", captured_cmd)
        idx = captured_cmd.index("--sandbox")
        self.assertEqual(captured_cmd[idx + 1], "read-only")

    @patch("subprocess.run")
    def test_condition_9_skip_git_repo_check_is_present(self, mock_run):
        """Condition 9: --skip-git-repo-check is present for isolated directory execution."""
        captured_cmd = []

        def fake_run(cmd, *args, **kwargs):
            captured_cmd.extend(cmd)
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("OK")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute("test")
        self.assertIn("--skip-git-repo-check", captured_cmd)

    @patch("subprocess.run")
    def test_condition_10_subprocess_working_dir_not_project(self, mock_run):
        """Condition 10: subprocess working directory is isolated and NOT the orchestrator project."""
        project_dir = os.path.abspath(os.getcwd())
        captured_cwd = []

        def fake_run(cmd, *args, **kwargs):
            captured_cwd.append(kwargs.get("cwd"))
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("OK")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute("test")

        exec_cwd = captured_cwd[0]
        self.assertIsNotNone(exec_cwd)
        self.assertNotEqual(os.path.abspath(exec_cwd), project_dir)

    @patch("subprocess.run")
    def test_condition_11_isolated_directory_contains_no_project_content(self, mock_run):
        """Condition 11: temporary execution directory contains no repository content or AGENTS.md."""
        captured_files = []

        def fake_run(cmd, *args, **kwargs):
            temp_dir = kwargs.get("cwd")
            # Record files in directory prior to writing output.txt
            captured_files.extend(os.listdir(temp_dir))
            out_file = os.path.join(temp_dir, "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("OK")
            return MagicMock(returncode=0, stdout="", stderr="")

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        executor.execute("test")

        self.assertNotIn("AGENTS.md", captured_files)
        self.assertNotIn("orchestrator", captured_files)
        self.assertNotIn(".git", captured_files)

    @patch("subprocess.run")
    def test_condition_12_final_response_extracted_correctly(self, mock_run):
        """Condition 12: final response extracted cleanly from -o output file or stdout fallback."""
        # 1. Extracted from output_file
        def fake_run_file(cmd, *args, **kwargs):
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("CLEAN_OUTPUT_FROM_FILE")
            return MagicMock(returncode=0, stdout="NOISY_STDOUT", stderr="SOME_STDERR")

        mock_run.side_effect = fake_run_file
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        self.assertEqual(executor.execute("test"), "CLEAN_OUTPUT_FROM_FILE")

        # 2. Fallback to stdout when output_file is missing
        def fake_run_stdout(cmd, *args, **kwargs):
            return MagicMock(returncode=0, stdout="FALLBACK_STDOUT_MESSAGE", stderr="PROGRESS_LOGS")

        mock_run.side_effect = fake_run_stdout
        self.assertEqual(executor.execute("test"), "FALLBACK_STDOUT_MESSAGE")

    @patch("subprocess.run")
    def test_condition_13_stderr_progress_does_not_contaminate_model_text(self, mock_run):
        """Condition 13: stderr progress (tokens used, banner, etc.) does not contaminate returned text."""
        stderr_noise = (
            "OpenAI Codex v0.155.1\n"
            "workdir: /tmp/xyz\n"
            "model: gpt-5.6-sol\n"
            "tokens used\n15,680\n"
        )
        def fake_run(cmd, *args, **kwargs):
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("PURE_MODEL_OUTPUT")
            return MagicMock(returncode=0, stdout="", stderr=stderr_noise)

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        res = executor.execute("test")
        self.assertEqual(res, "PURE_MODEL_OUTPUT")
        self.assertNotIn("OpenAI Codex", res)
        self.assertNotIn("tokens used", res)

    @patch("subprocess.run")
    def test_condition_14_hook_stop_failed_on_stderr_does_not_fail_process(self, mock_run):
        """Condition 14: hook: Stop Failed on stderr does not fail an otherwise successful process."""
        stderr_warning = "hook: Stop\nhook: Stop Failed\n"
        def fake_run(cmd, *args, **kwargs):
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("VALID_COMPLETION")
            return MagicMock(returncode=0, stdout="", stderr=stderr_warning)

        mock_run.side_effect = fake_run
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        res = executor.execute("test")
        self.assertEqual(res, "VALID_COMPLETION")

    @patch("subprocess.run")
    def test_condition_15_nonzero_exit_fails_closed(self, mock_run):
        """Condition 15: non-zero exit codes fail closed with typed ProviderError subclasses."""
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")

        # Auth failure
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error: Not authenticated. Please login.")
        with self.assertRaises(ProviderAuthError):
            executor.execute("test")

        # Quota / rate limit failure
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error: 429 rate limit exceeded. Insufficient quota.")
        with self.assertRaises(ProviderRateLimitError):
            executor.execute("test")

        # Generic failure
        mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="Unexpected internal error occurred.")
        with self.assertRaises(ProviderError):
            executor.execute("test")

    def test_condition_16_missing_executable_fails_closed(self):
        """Condition 16: missing codex executable fails closed with LiveProviderNotConfiguredError."""
        with patch("orchestrator.providers.shutil.which", return_value=None), \
             patch.dict(os.environ, {"APPDATA": "", "LOCALAPPDATA": ""}):
            with self.assertRaises(LiveProviderNotConfiguredError) as cm:
                CodexCliExecutor(model="gpt-5.6-sol")
            self.assertIn("LIVE_PROVIDER_NOT_CONFIGURED", str(cm.exception))

    @patch("subprocess.run")
    def test_condition_17_timeout_fails_closed(self, mock_run):
        """Condition 17: subprocess timeout raises ProviderTimeoutError."""
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["codex"], timeout=300.0)
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        with self.assertRaises(ProviderTimeoutError):
            executor.execute("test")

    @patch("subprocess.run")
    def test_condition_18_empty_output_fails_closed(self, mock_run):
        """Condition 18: empty or whitespace-only output raises ProviderEmptyResponseError."""
        # Empty file and empty stdout
        def fake_run_empty(cmd, *args, **kwargs):
            out_file = os.path.join(kwargs["cwd"], "output.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("   \n  ")
            return MagicMock(returncode=0, stdout="   \n ", stderr="")

        mock_run.side_effect = fake_run_empty
        executor = CodexCliExecutor(model="gpt-5.6-sol", cli_binary="/mock/npm/codex")
        with self.assertRaises(ProviderEmptyResponseError):
            executor.execute("test")

    def test_condition_19_existing_gemini_cli_behavior_remains_unchanged(self):
        """Condition 19: existing Gemini CLI provider behaves exactly as before."""
        env = {
            "CREATOR_PROVIDER": "gemini-cli",
            "CRITIC_PROVIDER": "gemini-cli",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/bin/agy"):
                executor = create_model_executor_from_env()
                self.assertIsInstance(executor, DualModelExecutor)
                self.assertIsInstance(executor.creator_executor, GeminiCliExecutor)
                self.assertIsInstance(executor.critic_executor, GeminiCliExecutor)
                self.assertEqual(executor.creator_executor.model, "gemini-3.8-flash-high")
                self.assertEqual(executor.critic_executor.model, "gemini-3.1-pro-high")

    def test_condition_20_existing_http_providers_remain_unchanged(self):
        """Condition 20: existing HTTP providers continue functioning as before."""
        env = {
            "CREATOR_API_KEY": "sk-creator-12345",
            "CREATOR_MODEL": "gpt-4o",
            "CRITIC_API_KEY": "sk-critic-12345",
            "CRITIC_MODEL": "claude-3-5-sonnet",
            "CRITIC_PROVIDER": "anthropic",
        }
        with patch.dict(os.environ, env, clear=True):
            executor = create_model_executor_from_env()
            self.assertIsInstance(executor, DualModelExecutor)
            self.assertIsInstance(executor.creator_executor, HttpModelExecutor)
            self.assertIsInstance(executor.critic_executor, HttpModelExecutor)
            self.assertEqual(executor.creator_executor.model, "gpt-4o")
            self.assertEqual(executor.critic_executor.model, "claude-3-5-sonnet")

    def test_condition_21_open_directed_behavior_remains_unchanged(self):
        """Condition 21: OPEN/DIRECTED creative direction behavior is unaffected."""
        brief_directed = {
            "ideation_mode": "DIRECTED",
            "core_idea": "Investigating customer bloat issue",
            "must_preserve": ["3 customer emails"],
        }
        direction = extract_creative_direction(brief_directed)
        self.assertEqual(direction.ideation_mode, IdeationMode.DIRECTED)
        self.assertEqual(direction.core_idea, "Investigating customer bloat issue")
        self.assertEqual(direction.must_preserve, ["3 customer emails"])

        brief_open = {"brand": "Northstar Lab"}
        direction_open = extract_creative_direction(brief_open)
        self.assertEqual(direction_open.ideation_mode, IdeationMode.OPEN)
        self.assertIsNone(direction_open.core_idea)


if __name__ == "__main__":
    unittest.main()
