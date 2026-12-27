"""
Unit tests for Model Provider layer (Phase 7).

Verifies:
- HttpModelExecutor request payload and header construction (OpenAI and Anthropic).
- HttpModelExecutor response parsing across valid responses.
- Error classification: Auth, RateLimit, Network, Timeout, Malformed, Empty.
- DualModelExecutor routing between Creator and Critic based on system prompt.
- Environment configuration resolution and fail-closed LIVE_PROVIDER_NOT_CONFIGURED reporting.
"""

import json
import os
import socket
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.providers import (
    GeminiCliExecutor,
    DualModelExecutor,
    HttpModelExecutor,
    LiveProviderNotConfiguredError,
    ProviderAuthError,
    ProviderEmptyResponseError,
    ProviderError,
    ProviderMalformedResponseError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    create_model_executor_from_env,
    resolve_executor,
)


class TestProviders(unittest.TestCase):

    def test_openai_request_construction(self):
        executor = HttpModelExecutor(
            api_key="test-sk-12345",
            model="gpt-4o",
            base_url="https://api.openai.com/v1",
            provider_type="openai",
        )
        req = executor._build_request(prompt="User prompt here", system_prompt="# SYSTEM PROMPT")
        self.assertEqual(req.full_url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(req.headers.get("Authorization"), "Bearer test-sk-12345")
        self.assertEqual(req.headers.get("Content-type"), "application/json")

        payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(payload["model"], "gpt-4o")
        self.assertEqual(len(payload["messages"]), 2)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], "# SYSTEM PROMPT")
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertEqual(payload["messages"][1]["content"], "User prompt here")

    def test_anthropic_request_construction(self):
        executor = HttpModelExecutor(
            api_key="test-ant-key-999",
            model="claude-3-5-sonnet",
            base_url="https://api.anthropic.com/v1",
            provider_type="anthropic",
        )
        req = executor._build_request(prompt="Anthropic prompt", system_prompt="# CRITIC AGENT V1.5")
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(req.headers.get("X-api-key"), "test-ant-key-999")
        self.assertEqual(req.headers.get("Anthropic-version"), "2023-06-01")

        payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(payload["model"], "claude-3-5-sonnet")
        self.assertEqual(payload["system"], "# CRITIC AGENT V1.5")
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["messages"][0]["content"], "Anthropic prompt")

    def test_parse_openai_response(self):
        executor = HttpModelExecutor(api_key="key", model="model")
        sample_response = json.dumps({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "  Generated text from OpenAI  "
                    }
                }
            ]
        })
        parsed = executor._parse_response(sample_response)
        self.assertEqual(parsed, "Generated text from OpenAI")

    def test_parse_anthropic_response(self):
        executor = HttpModelExecutor(api_key="key", model="model", provider_type="anthropic")
        sample_response = json.dumps({
            "content": [
                {
                    "type": "text",
                    "text": "Generated text from Anthropic"
                }
            ]
        })
        parsed = executor._parse_response(sample_response)
        self.assertEqual(parsed, "Generated text from Anthropic")

    def test_parse_empty_response_fails(self):
        executor = HttpModelExecutor(api_key="key", model="model")
        sample_response = json.dumps({
            "choices": [{"message": {"content": "   \n\t  "}}]
        })
        with self.assertRaises(ProviderEmptyResponseError):
            executor._parse_response(sample_response)

    def test_parse_malformed_json_fails(self):
        executor = HttpModelExecutor(api_key="key", model="model")
        with self.assertRaises(ProviderMalformedResponseError):
            executor._parse_response("not a json string")

    def test_parse_missing_choices_fails(self):
        executor = HttpModelExecutor(api_key="key", model="model")
        with self.assertRaises(ProviderMalformedResponseError):
            executor._parse_response(json.dumps({"some_key": "val"}))

    @patch("urllib.request.urlopen")
    def test_auth_error_classification(self, mock_urlopen):
        err = urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},
            fp=None,
        )
        mock_urlopen.side_effect = err
        executor = HttpModelExecutor(api_key="bad_key", model="gpt-4o")

        with self.assertRaises(ProviderAuthError):
            executor.execute("test prompt")

    @patch("urllib.request.urlopen")
    def test_rate_limit_error_classification(self, mock_urlopen):
        err = urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=429,
            msg="Rate limit reached",
            hdrs={},
            fp=None,
        )
        mock_urlopen.side_effect = err
        executor = HttpModelExecutor(api_key="key", model="gpt-4o")

        with self.assertRaises(ProviderRateLimitError):
            executor.execute("test prompt")

    @patch("urllib.request.urlopen")
    def test_timeout_classification(self, mock_urlopen):
        mock_urlopen.side_effect = socket.timeout("timed out")
        executor = HttpModelExecutor(api_key="key", model="gpt-4o")

        with self.assertRaises(ProviderTimeoutError):
            executor.execute("test prompt")

    def test_dual_model_executor_routing(self):
        creator_exec = FakeModelExecutor(default_response="CREATOR RESPONSE")
        critic_exec = FakeModelExecutor(default_response="CRITIC RESPONSE")

        dual = DualModelExecutor(creator_executor=creator_exec, critic_executor=critic_exec)

        # Creator call
        res_creator = dual.execute(prompt="make concepts", system_prompt="# CREATOR AGENT V1.8")
        self.assertEqual(res_creator, "CREATOR RESPONSE")
        self.assertEqual(len(creator_exec.call_history), 1)
        self.assertEqual(len(critic_exec.call_history), 0)

        # Critic call
        res_critic = dual.execute(prompt="evaluate concepts", system_prompt="# CRITIC AGENT V1.5")
        self.assertEqual(res_critic, "CRITIC RESPONSE")
        self.assertEqual(len(critic_exec.call_history), 1)
        self.assertEqual(len(creator_exec.call_history), 1)

    def test_resolve_executor_without_credentials_fails_closed_when_fake_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(create_model_executor_from_env())
            with self.assertRaises(LiveProviderNotConfiguredError) as cm:
                resolve_executor(allow_fake_fallback=False)
            self.assertIn("LIVE_PROVIDER_NOT_CONFIGURED", str(cm.exception))

    def test_resolve_executor_with_fake_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            exec_resolved = resolve_executor(allow_fake_fallback=True)
            self.assertIsInstance(exec_resolved, FakeModelExecutor)


class TestGeminiCliProvider(unittest.TestCase):
    """
    Test suite for GeminiCliExecutor and Gemini CLI provider integration.
    Verifies all 12 contractual specifications.
    """

    def test_creator_provider_constructs_gemini_3_8_flash_high(self):
        """Condition 1: Creator provider defaults to gemini-3.8-flash-high."""
        with patch.dict(os.environ, {"CREATOR_PROVIDER": "gemini-cli"}, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/bin/agy"):
                executor = create_model_executor_from_env()
                self.assertIsInstance(executor, GeminiCliExecutor)
                self.assertEqual(executor.model, "gemini-3.8-flash-high")

    def test_critic_provider_constructs_gemini_3_1_pro_high(self):
        """Condition 2: Critic provider defaults to gemini-3.1-pro-high."""
        with patch.dict(os.environ, {"CRITIC_PROVIDER": "gemini-cli"}, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/bin/agy"):
                executor = create_model_executor_from_env()
                self.assertIsInstance(executor, GeminiCliExecutor)
                self.assertEqual(executor.model, "gemini-3.1-pro-high")

    @patch("subprocess.run")
    def test_system_prompt_and_prompt_reach_cli_payload_intact(self, mock_run):
        """Condition 3: system_prompt and prompt reach CLI payload intact with text-only header."""
        mock_run.return_value = MagicMock(returncode=0, stdout="CLI output text", stderr="")
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")
        sys_prompt = "# CREATOR AGENT V1.8\nRule: Do not deviate."
        user_prompt = "Generate 3 concepts for: Northstar Lab dessert."

        res = executor.execute(prompt=user_prompt, system_prompt=sys_prompt)
        self.assertEqual(res, "CLI output text")

        self.assertTrue(mock_run.called)
        cmd = mock_run.call_args[0][0]
        self.assertIn("-p", cmd)
        p_idx = cmd.index("-p")
        combined = cmd[p_idx + 1]

        # Header check
        self.assertIn("# TEXT-ONLY MODEL EXECUTION", combined)
        # System prompt verbatim
        self.assertIn("<SYSTEM INSTRUCTIONS>\n\n# CREATOR AGENT V1.8\nRule: Do not deviate.", combined)
        # User prompt verbatim
        self.assertIn("<USER / TASK INPUT>\n\nGenerate 3 concepts for: Northstar Lab dessert.", combined)
        # Flags
        self.assertIn("--sandbox", cmd)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--model", cmd)
        m_idx = cmd.index("--model")
        self.assertEqual(cmd[m_idx + 1], "gemini-3.8-flash-high")

    @patch("subprocess.run")
    def test_subprocess_uses_shell_false(self, mock_run):
        """Condition 4: Subprocess invocation strictly enforces shell=False."""
        mock_run.return_value = MagicMock(returncode=0, stdout="OK", stderr="")
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")
        executor.execute("test prompt")

        self.assertTrue(mock_run.called)
        _, kwargs = mock_run.call_args
        self.assertFalse(kwargs.get("shell"), "Subprocess must enforce shell=False")
        self.assertEqual(kwargs.get("timeout"), 180.0)
        self.assertTrue(kwargs.get("capture_output"))

    @patch("subprocess.run")
    def test_successful_stdout_returned_verbatim_except_outer_whitespace(self, mock_run):
        """Condition 5: Stdout is returned verbatim except outer whitespace stripping."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="  \nLine 1: Concept details.\nLine 2: Exact pacing.\n  \t",
            stderr="",
        )
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")
        output = executor.execute("run task")
        self.assertEqual(output, "Line 1: Concept details.\nLine 2: Exact pacing.")

    @patch("subprocess.run")
    def test_empty_output_fails_closed(self, mock_run):
        """Condition 6: Empty stdout or whitespace-only completion raises ProviderEmptyResponseError."""
        mock_run.return_value = MagicMock(returncode=0, stdout="   \n\t   \n", stderr="")
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")
        with self.assertRaises(ProviderEmptyResponseError):
            executor.execute("run task")

        # Empty prompt also raises ProviderEmptyResponseError
        with self.assertRaises(ProviderEmptyResponseError):
            executor.execute("   \n\t  ")

    @patch("subprocess.run")
    def test_nonzero_exit_fails_closed(self, mock_run):
        """Condition 7: Non-zero exit codes fail closed with dedicated mapped exceptions."""
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")

        # Auth error
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error: login required, unauthorized session")
        with self.assertRaises(ProviderAuthError):
            executor.execute("task")

        # Rate limit error
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="HTTP 429: resource exhausted quota limit")
        with self.assertRaises(ProviderRateLimitError):
            executor.execute("task")

        # Model unavailable
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error: invalid model selection")
        with self.assertRaises(ProviderNetworkError):
            executor.execute("task")

        # General non-zero exit
        mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="Process crashed unexpectedly")
        with self.assertRaises(ProviderError):
            executor.execute("task")

    @patch("subprocess.run")
    def test_timeout_fails_closed(self, mock_run):
        """Condition 8: Subprocess timeout raises ProviderTimeoutError."""
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["agy"], timeout=180.0)
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/bin/agy")
        with self.assertRaises(ProviderTimeoutError):
            executor.execute("task")

    @patch("subprocess.run")
    def test_missing_agy_executable_fails_closed(self, mock_run):
        """Condition 9: Missing agy executable fails closed with LiveProviderNotConfiguredError."""
        # Execution time FileNotFoundError
        mock_run.side_effect = FileNotFoundError("File not found")
        executor = GeminiCliExecutor(model="gemini-3.8-flash-high", cli_binary="/mock/bin/agy")
        with self.assertRaises(LiveProviderNotConfiguredError) as cm:
            executor.execute("task")
        self.assertIn("LIVE_PROVIDER_NOT_CONFIGURED", str(cm.exception))

        # Instantiation time when binary does not exist
        with patch("orchestrator.providers.shutil.which", return_value=None), \
             patch.dict(os.environ, {"LOCALAPPDATA": "", "USERPROFILE": ""}):
            with self.assertRaises(LiveProviderNotConfiguredError) as cm2:
                GeminiCliExecutor(model="gemini-3.8-flash-high")
            self.assertIn("LIVE_PROVIDER_NOT_CONFIGURED", str(cm2.exception))

    def test_gemini_provider_requires_no_api_key(self):
        """Condition 10: Gemini CLI provider initializes without any API keys."""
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

    def test_existing_http_provider_behavior_remains_unchanged(self):
        """Condition 11: Existing HTTP providers continue functioning as before."""
        env = {
            "CREATOR_API_KEY": "sk-mock-creator-12345",
            "CREATOR_MODEL": "gpt-4o",
        }
        with patch.dict(os.environ, env, clear=True):
            executor = create_model_executor_from_env()
            self.assertIsInstance(executor, HttpModelExecutor)
            self.assertEqual(executor.model, "gpt-4o")

        env_both = {
            "OPENAI_API_KEY": "sk-mock-key-12345",
            "CREATOR_MODEL": "gpt-4o",
            "CRITIC_MODEL": "gpt-4o-mini",
        }
        with patch.dict(os.environ, env_both, clear=True):
            dual = create_model_executor_from_env()
            self.assertIsInstance(dual, DualModelExecutor)
            self.assertIsInstance(dual.creator_executor, HttpModelExecutor)
            self.assertIsInstance(dual.critic_executor, HttpModelExecutor)
            self.assertEqual(dual.creator_executor.model, "gpt-4o")
            self.assertEqual(dual.critic_executor.model, "gpt-4o-mini")

    def test_creator_and_critic_remain_independently_configured(self):
        """Condition 12: Creator and Critic can be configured with completely different providers."""
        env = {
            "CREATOR_PROVIDER": "gemini-cli",
            "CREATOR_MODEL": "gemini-3.8-flash-high",
            "CRITIC_PROVIDER": "openai",
            "CRITIC_API_KEY": "sk-critic-key",
            "CRITIC_MODEL": "gpt-4o-mini",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("orchestrator.providers.shutil.which", return_value="/mock/bin/agy"):
                executor = create_model_executor_from_env()
                self.assertIsInstance(executor, DualModelExecutor)
                self.assertIsInstance(executor.creator_executor, GeminiCliExecutor)
                self.assertIsInstance(executor.critic_executor, HttpModelExecutor)
                self.assertEqual(executor.creator_executor.model, "gemini-3.8-flash-high")
                self.assertEqual(executor.critic_executor.model, "gpt-4o-mini")


if __name__ == "__main__":
    unittest.main()

