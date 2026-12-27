"""
Model Provider integration layer for Short-Form Content Orchestrator V1.

Provides production adapters implementing ModelExecutor without coupling the
orchestration engine to any single vendor.

Supported Providers:
1. Gemini CLI (agy): Local authenticated CLI text model backend (Primary).
2. OpenAI Codex CLI (codex): Local authenticated CLI text model backend (Backup transport).
3. OpenAI-compatible HTTP Provider: REST API using standard library urllib.
4. Anthropic-compatible HTTP Provider: REST API using standard library urllib.

Guarantees:
- Zero external package dependencies (built on standard library urllib and subprocess).
- Independent configuration for Creator Model and Critic Model.
- Zero secret exposure: API keys are read from environment variables, never hardcoded
  and never saved to session files.
- Fail-closed error handling: Timeouts, authentication errors, rate limits, malformed
  responses, and empty responses raise dedicated exceptions without corrupting state
  or consuming creative revision budgets.
- If live credentials are not configured, cleanly reports LIVE_PROVIDER_NOT_CONFIGURED.
- DualModelExecutor routes seamlessly between Creator and Critic models based on role.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from orchestrator.agent_harness import FakeModelExecutor, ModelExecutor


# Dedicated exceptions

class ProviderError(Exception):
    """Base exception for all model provider failures."""
    pass


class LiveProviderNotConfiguredError(ProviderError):
    """
    Raised when live model execution is attempted but required credentials
    or provider configurations are missing from the environment.
    """
    def __init__(self, message: str = "LIVE_PROVIDER_NOT_CONFIGURED"):
        super().__init__(message)


class ProviderTimeoutError(ProviderError):
    """Raised when a model provider request exceeds timeout limit."""
    pass


class ProviderAuthError(ProviderError):
    """Raised when provider returns HTTP 401 or 403 authentication error."""
    pass


class ProviderRateLimitError(ProviderError):
    """Raised when provider returns HTTP 429 rate limit error."""
    pass


class ProviderNetworkError(ProviderError):
    """Raised on connection error, DNS failure, or 5xx server error."""
    pass


class ProviderMalformedResponseError(ProviderError):
    """Raised when provider returns invalid JSON or unexpected response structure."""
    pass


class ProviderEmptyResponseError(ProviderError):
    """Raised when provider returns an empty or whitespace-only completion."""
    pass


# Gemini CLI executor

class GeminiCliExecutor(ModelExecutor):
    """
    Executes prompts using Gemini CLI ('agy') in non-interactive print mode.
    Operates strictly as a text model backend without executing tools or modifying files.

    Expected CLI invocation:
    agy -p "<combined_prompt>" --model <model_slug> --sandbox --disable-slash-commands
    """

    def __init__(
        self,
        model: str,
        timeout: float = 180.0,
        cli_binary: Optional[str] = None,
        sandbox: bool = True,
        disable_slash_commands: bool = True,
    ):
        if not model or not model.strip():
            raise LiveProviderNotConfiguredError(
                "LIVE_PROVIDER_NOT_CONFIGURED: Missing model slug for Gemini CLI."
            )
        self.model = model.strip()
        self.timeout = timeout
        self.sandbox = sandbox
        self.disable_slash_commands = disable_slash_commands
        self.cli_binary = self._resolve_cli_binary(cli_binary)
        self.call_history: List[Dict[str, Any]] = []

    def _resolve_cli_binary(self, custom_path: Optional[str] = None) -> str:
        """Finds 'agy' executable in custom path, PATH, or standard installation paths."""
        if custom_path:
            return custom_path

        # Windows standard user local data path (prefer direct .exe over .cmd wrapper)
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        if local_appdata:
            candidate = Path(local_appdata) / "agy" / "bin" / "agy.exe"
            if candidate.is_file():
                return str(candidate)

        # Standard resolution: PATH search for agy.exe or agy
        resolved = shutil.which("agy.exe") or shutil.which("agy")
        if resolved:
            return resolved

        # User profile fallback
        user_profile = os.environ.get("USERPROFILE", "")
        if user_profile:
            candidate2 = Path(user_profile) / ".gemini" / "bin" / "agy.cmd"
            if candidate2.is_file():
                return str(candidate2)

        raise LiveProviderNotConfiguredError(
            "LIVE_PROVIDER_NOT_CONFIGURED: Gemini CLI executable 'agy' was not found on PATH or standard installation directories."
        )

    def _build_combined_prompt(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Constructs deterministic combined prompt for Gemini CLI print mode.
        Explicitly enforces text-only model execution to prevent workspace contamination.
        Preserves exact content of system_prompt and prompt without alteration.
        """
        safety_header = (
            "# TEXT-ONLY MODEL EXECUTION\n"
            "You are acting as a text-only completion backend. "
            "Output ONLY the response fulfilling the task below. "
            "Do not execute commands, modify files, browse workspace, or provide conversational commentary "
            "outside the requested output."
        )

        parts = [safety_header]
        if system_prompt and system_prompt.strip():
            parts.append(f"<SYSTEM INSTRUCTIONS>\n\n{system_prompt.strip()}")
        parts.append(f"<USER / TASK INPUT>\n\n{prompt.strip()}")
        return "\n\n".join(parts)

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Executes prompt non-interactively via agy CLI print mode.
        Fails closed on error without advancing state or consuming revision budget.
        """
        if not prompt or not prompt.strip():
            raise ProviderEmptyResponseError("Cannot execute Gemini CLI with empty prompt.")

        combined_prompt = self._build_combined_prompt(prompt, system_prompt)

        use_stdin = len(combined_prompt) > 8000
        if use_stdin:
            cmd = [
                self.cli_binary,
                "--model",
                self.model,
                "--input-format",
                "text",
            ]
            stdin_data = combined_prompt
        else:
            cmd = [
                self.cli_binary,
                "-p",
                combined_prompt,
                "--model",
                self.model,
            ]
            stdin_data = None

        if self.sandbox:
            cmd.append("--sandbox")
        if self.disable_slash_commands:
            cmd.append("--disable-slash-commands")

        self.call_history.append({"model": self.model, "prompt_len": len(prompt)})

        try:
            result = subprocess.run(
                cmd,
                input=stdin_data,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                shell=False,
            )
        except FileNotFoundError as e:
            if not use_stdin and (getattr(e, "winerror", None) == 206 or getattr(e, "errno", None) == 7):
                retry_cmd = [
                    self.cli_binary,
                    "--model",
                    self.model,
                    "--input-format",
                    "text",
                ]
                if self.sandbox:
                    retry_cmd.append("--sandbox")
                if self.disable_slash_commands:
                    retry_cmd.append("--disable-slash-commands")
                try:
                    result = subprocess.run(
                        retry_cmd,
                        input=combined_prompt,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout,
                        shell=False,
                    )
                except Exception as retry_err:
                    raise ProviderError(f"Gemini CLI failed via stdin fallback: {retry_err}") from retry_err
            else:
                raise LiveProviderNotConfiguredError(
                    f"LIVE_PROVIDER_NOT_CONFIGURED: Gemini CLI executable '{self.cli_binary}' was not found: {e}"
                ) from e
        except subprocess.TimeoutExpired as e:
            raise ProviderTimeoutError(
                f"Gemini CLI model execution timed out after {self.timeout} seconds."
            ) from e
        except Exception as e:
            raise ProviderError(f"Unexpected error launching Gemini CLI subprocess: {e}") from e

        # Handle non-zero exit
        if result.returncode != 0:
            err_msg = (result.stderr or result.stdout or "").strip()
            low_err = err_msg.lower()
            if any(k in low_err for k in ("auth", "unauthorized", "login", "not authenticated", "permission denied")):
                raise ProviderAuthError(
                    f"Gemini CLI authentication error (exit code {result.returncode}): {err_msg}"
                )
            if any(k in low_err for k in ("quota", "rate limit", "resource exhausted", "429")):
                raise ProviderRateLimitError(
                    f"Gemini CLI quota or rate limit error (exit code {result.returncode}): {err_msg}"
                )
            if "model" in low_err and any(k in low_err for k in ("not found", "unavailable", "unknown model", "invalid")):
                raise ProviderNetworkError(
                    f"Gemini CLI model unavailable (exit code {result.returncode}): {err_msg}"
                )
            raise ProviderError(
                f"Gemini CLI failed with exit code {result.returncode}: {err_msg}"
            )

        output = result.stdout.strip()
        if not output:
            raise ProviderEmptyResponseError(
                "Gemini CLI returned empty or whitespace-only model response."
            )

        return output


# Codex CLI executor (backup transport)

class CodexCliExecutor(ModelExecutor):
    """
    Executes prompts using OpenAI Codex CLI ('codex') in non-interactive exec mode.
    Operates strictly as a backup text model backend without inspecting or modifying files.

    Expected CLI invocation:
    codex exec --ephemeral --model <model> --sandbox read-only --skip-git-repo-check --cd <temp_dir> -o <output_file> -
    """

    def __init__(
        self,
        model: str = "gpt-5.6-sol",
        timeout: float = 300.0,
        cli_binary: Optional[str] = None,
        sandbox: str = "read-only",
        ephemeral: bool = True,
        skip_git_repo_check: bool = True,
    ):
        if not model or not model.strip():
            raise LiveProviderNotConfiguredError(
                "LIVE_PROVIDER_NOT_CONFIGURED: Missing model slug for Codex CLI."
            )
        self.model = model.strip()
        self.timeout = timeout
        self.sandbox = sandbox
        self.ephemeral = ephemeral
        self.skip_git_repo_check = skip_git_repo_check
        self.cli_binary = self._resolve_cli_binary(cli_binary)
        self.call_history: List[Dict[str, Any]] = []

    def _resolve_cli_binary(self, custom_path: Optional[str] = None) -> str:
        """Finds 'codex' executable in custom path, PATH, or standard npm installation directories."""
        if custom_path:
            return custom_path

        # Standard resolution: PATH search for codex, codex.cmd, codex.exe
        resolved = (
            shutil.which("codex")
            or shutil.which("codex.cmd")
            or shutil.which("codex.exe")
        )
        if resolved:
            return resolved

        # Windows standard user npm roaming path
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            candidate = Path(appdata) / "npm" / "codex.cmd"
            if candidate.is_file():
                return str(candidate)
            candidate2 = Path(appdata) / "npm" / "codex"
            if candidate2.is_file():
                return str(candidate2)

        # Local appdata fallback
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        if local_appdata:
            candidate3 = Path(local_appdata) / "Programs" / "codex" / "codex.exe"
            if candidate3.is_file():
                return str(candidate3)

        raise LiveProviderNotConfiguredError(
            "LIVE_PROVIDER_NOT_CONFIGURED: Codex CLI executable 'codex' was not found on PATH or standard installation directories."
        )

    def _build_combined_prompt(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Constructs deterministic combined prompt for Codex CLI exec mode.
        Explicitly enforces text-only model execution to prevent workspace contamination.
        Preserves exact content of system_prompt and prompt without alteration.
        """
        safety_header = (
            "TEXT-ONLY MODEL EXECUTION\n\n"
            "Act only as the requested Creator or Critic model.\n\n"
            "Return the requested textual response.\n\n"
            "Do not inspect files.\n"
            "Do not edit files.\n"
            "Do not run implementation tasks.\n"
            "Do not modify the environment."
        )
        parts = [safety_header]
        if system_prompt and system_prompt.strip():
            parts.append(f"<SYSTEM INSTRUCTIONS>\n\n{system_prompt.strip()}")
        parts.append(f"<USER / TASK INPUT>\n\n{prompt.strip()}")
        return "\n\n".join(parts)

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Executes prompt non-interactively via codex exec.
        Executes in an isolated temporary directory outside the project repository.
        Fails closed on error without advancing state or consuming revision budget.
        """
        if not prompt or not prompt.strip():
            raise ProviderEmptyResponseError("Cannot execute Codex CLI with empty prompt.")

        combined_prompt = self._build_combined_prompt(prompt, system_prompt)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = os.path.join(temp_dir, "output.txt")
            cmd = [self.cli_binary, "exec"]
            if self.ephemeral:
                cmd.append("--ephemeral")
            cmd.extend(["--model", self.model])
            if self.sandbox:
                cmd.extend(["--sandbox", self.sandbox])
            if self.skip_git_repo_check:
                cmd.append("--skip-git-repo-check")
            cmd.extend(["--cd", temp_dir])
            cmd.extend(["-o", output_file])
            cmd.append("-")

            self.call_history.append({"model": self.model, "prompt_len": len(prompt), "cwd": temp_dir})

            try:
                result = subprocess.run(
                    cmd,
                    input=combined_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=temp_dir,
                    shell=False,
                )
            except FileNotFoundError as e:
                raise LiveProviderNotConfiguredError(
                    f"LIVE_PROVIDER_NOT_CONFIGURED: Codex CLI executable '{self.cli_binary}' was not found: {e}"
                ) from e
            except subprocess.TimeoutExpired as e:
                raise ProviderTimeoutError(
                    f"Codex CLI model execution timed out after {self.timeout} seconds."
                ) from e
            except Exception as e:
                raise ProviderError(f"Unexpected error launching Codex CLI subprocess: {e}") from e

            # Handle non-zero exit
            if result.returncode != 0:
                err_msg = (result.stderr or result.stdout or "").strip()
                low_err = err_msg.lower()
                if any(k in low_err for k in ("auth", "unauthorized", "login", "not authenticated", "sign in", "api key")):
                    raise ProviderAuthError(
                        f"Codex CLI authentication error (exit code {result.returncode}): {err_msg}"
                    )
                if any(k in low_err for k in ("quota", "rate limit", "resource exhausted", "429", "insufficient_quota")):
                    raise ProviderRateLimitError(
                        f"Codex CLI rate limit or quota error (exit code {result.returncode}): {err_msg}"
                    )
                if any(k in low_err for k in ("model_not_found", "invalid_model", "unsupported model", "does not exist")):
                    raise ProviderError(
                        f"Codex CLI model error (exit code {result.returncode}): {err_msg}"
                    )
                raise ProviderError(
                    f"Codex CLI process failed with exit code {result.returncode}: {err_msg}"
                )

            # Final response extraction:
            # 1. Prefer -o output_file if present and non-empty
            final_output = ""
            if os.path.isfile(output_file):
                try:
                    with open(output_file, "r", encoding="utf-8", errors="replace") as f:
                        final_output = f.read().strip()
                except Exception:
                    final_output = ""

            # 2. Fallback to stdout if output file was empty or missing
            if not final_output:
                final_output = result.stdout.strip()

            if not final_output:
                raise ProviderEmptyResponseError(
                    "Codex CLI returned empty or whitespace-only model response."
                )

            return final_output


# HTTP model executor (standard library based)

class HttpModelExecutor(ModelExecutor):
    """
    Provider-agnostic HTTP Model Executor for OpenAI-compatible and
    Anthropic-compatible completion endpoints.
    Uses standard library urllib.request (zero third-party dependencies).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        provider_type: str = "openai",
        timeout: float = 60.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        if not api_key or not api_key.strip():
            raise LiveProviderNotConfiguredError("LIVE_PROVIDER_NOT_CONFIGURED: Missing API key.")
        if not model or not model.strip():
            raise LiveProviderNotConfiguredError("LIVE_PROVIDER_NOT_CONFIGURED: Missing model name.")

        self.api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.provider_type = provider_type.lower()
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self.call_history: List[Dict[str, Any]] = []

    def _build_request(self, prompt: str, system_prompt: Optional[str]) -> urllib.request.Request:
        """Constructs HTTP request payload and headers by provider type."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "ShortFormContentOrchestrator/1.0",
        }
        headers.update(self.extra_headers)

        if self.provider_type == "anthropic":
            url = f"{self.base_url}/messages"
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
            body: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system_prompt:
                body["system"] = system_prompt

        else:
            # Default: OpenAI-compatible /chat/completions
            url = f"{self.base_url}/chat/completions"
            headers["Authorization"] = f"Bearer {self.api_key}"
            messages: List[Dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            body = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.7,
            }

        encoded_data = json.dumps(body).encode("utf-8")
        return urllib.request.Request(url, data=encoded_data, headers=headers, method="POST")

    def _parse_response(self, response_body: str) -> str:
        """Parses raw HTTP JSON response body and extracts text content."""
        try:
            data = json.loads(response_body)
        except Exception as e:
            raise ProviderMalformedResponseError(f"Invalid JSON returned from provider: {e}") from e

        if not isinstance(data, dict):
            raise ProviderMalformedResponseError("Expected top-level JSON object from provider.")

        text = ""
        if self.provider_type == "anthropic":
            content = data.get("content")
            if isinstance(content, list) and len(content) > 0:
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text += block.get("text", "")
            elif isinstance(data.get("completion"), str):
                text = data["completion"]
            else:
                raise ProviderMalformedResponseError("Anthropic response missing 'content' array.")
        else:
            # OpenAI format
            choices = data.get("choices")
            if not isinstance(choices, list) or len(choices) == 0:
                raise ProviderMalformedResponseError("OpenAI response missing 'choices' array.")
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    text = message.get("content", "")
                elif "text" in first:
                    text = first.get("text", "")
            if not text and "error" in data:
                raise ProviderError(f"Provider returned error: {data['error']}")

        text = text.strip()
        if not text:
            raise ProviderEmptyResponseError("Model returned empty or whitespace-only response.")

        return text

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Executes completion with robust fail-closed error classification."""
        req = self._build_request(prompt, system_prompt)
        self.call_history.append({"model": self.model, "prompt_len": len(prompt)})

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_bytes = resp.read()
                resp_text = resp_bytes.decode("utf-8")
                return self._parse_response(resp_text)

        except urllib.error.HTTPError as e:
            status = e.code
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass

            if status in (401, 403):
                raise ProviderAuthError(f"Authentication failed ({status}): {err_body}") from e
            elif status == 429:
                raise ProviderRateLimitError(f"Rate limit exceeded (429): {err_body}") from e
            elif status >= 500:
                raise ProviderNetworkError(f"Provider server error ({status}): {err_body}") from e
            else:
                raise ProviderError(f"HTTP error ({status}): {err_body}") from e

        except (urllib.error.URLError, socket.timeout) as e:
            if isinstance(e, socket.timeout) or "timed out" in str(e).lower():
                raise ProviderTimeoutError(f"Request timed out after {self.timeout}s: {e}") from e
            raise ProviderNetworkError(f"Network error connecting to provider: {e}") from e

        except (ProviderError, ProviderMalformedResponseError, ProviderEmptyResponseError):
            raise
        except Exception as e:
            raise ProviderError(f"Unexpected error executing model call: {e}") from e


# Dual model executor (creator & critic routing)

class DualModelExecutor(ModelExecutor):
    """
    Combines independent ModelExecutors for Creator and Critic.
    Inspects system_prompt to route Creator prompts to creator_executor
    and Critic prompts to critic_executor.
    """

    def __init__(
        self,
        creator_executor: ModelExecutor,
        critic_executor: ModelExecutor,
    ):
        self.creator_executor = creator_executor
        self.critic_executor = critic_executor
        self.call_log: List[Dict[str, str]] = []

    def execute(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Routes execution based on system prompt signature."""
        is_critic = False
        if system_prompt:
            upper_sys = system_prompt.upper()
            if "CRITIC AGENT" in upper_sys or "CRITIC SCRIPT" in upper_sys:
                is_critic = True

        target_role = "critic" if is_critic else "creator"
        self.call_log.append({"role": target_role})

        if is_critic:
            return self.critic_executor.execute(prompt=prompt, system_prompt=system_prompt)
        return self.creator_executor.execute(prompt=prompt, system_prompt=system_prompt)


# Environment-based configuration resolver

def create_model_executor_from_env() -> Optional[ModelExecutor]:
    """
    Attempts to instantiate live ModelExecutors from environment variables:

    Gemini CLI Support (Primary):
    - CREATOR_PROVIDER='gemini-cli'
    - CREATOR_MODEL='gemini-3.8-flash-high' (default)
    - CRITIC_PROVIDER='gemini-cli'
    - CRITIC_MODEL='gemini-3.1-pro-high' (default)
    (Requires NO API key; reuses existing local Gemini CLI session).

    Codex CLI Support (Backup Transport):
    - CREATOR_PROVIDER='codex-cli' or 'codex'
    - CREATOR_MODEL='gpt-5.6-sol' (default)
    - CRITIC_PROVIDER='codex-cli' or 'codex'
    - CRITIC_MODEL='gpt-5.6-sol' (default)
    (Requires NO API key; reuses existing local Codex session).

    HTTP Providers:
    - CREATOR_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
    - CRITIC_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
    - CREATOR_PROVIDER ('openai' or 'anthropic')
    - CRITIC_PROVIDER ('openai' or 'anthropic')

    Returns None if no live providers or credentials are configured.
    """
    default_provider = os.getenv("MODEL_PROVIDER", "").strip().lower()
    creator_provider = (os.getenv("CREATOR_PROVIDER") or default_provider).strip().lower()
    critic_provider = (os.getenv("CRITIC_PROVIDER") or default_provider).strip().lower()

    creator_exec: Optional[ModelExecutor] = None
    critic_exec: Optional[ModelExecutor] = None

    # 1. Creator resolution
    if creator_provider in ("gemini-cli", "gemini", "agy"):
        creator_model = os.getenv("CREATOR_MODEL", "gemini-3.8-flash-high").strip()
        creator_exec = GeminiCliExecutor(model=creator_model)
    elif creator_provider in ("codex-cli", "codex"):
        creator_model = os.getenv("CREATOR_MODEL", "gpt-5.6-sol").strip()
        creator_exec = CodexCliExecutor(model=creator_model)
    else:
        creator_key = os.getenv("CREATOR_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if creator_key:
            c_prov = creator_provider or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY") else "openai")
            c_model = os.getenv("CREATOR_MODEL", "gpt-4o")
            c_base = os.getenv("CREATOR_BASE_URL", "https://api.openai.com/v1" if c_prov == "openai" else "https://api.anthropic.com/v1")
            creator_exec = HttpModelExecutor(
                api_key=creator_key,
                model=c_model,
                base_url=c_base,
                provider_type=c_prov,
            )

    # 2. Critic resolution
    if critic_provider in ("gemini-cli", "gemini", "agy"):
        critic_model = os.getenv("CRITIC_MODEL", "gemini-3.1-pro-high").strip()
        critic_exec = GeminiCliExecutor(model=critic_model)
    elif critic_provider in ("codex-cli", "codex"):
        critic_model = os.getenv("CRITIC_MODEL", "gpt-5.6-sol").strip()
        critic_exec = CodexCliExecutor(model=critic_model)
    else:
        critic_key = os.getenv("CRITIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if critic_key:
            cr_prov = critic_provider or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY") else "openai")
            cr_model = os.getenv("CRITIC_MODEL", "gpt-4o")
            cr_base = os.getenv("CRITIC_BASE_URL", "https://api.openai.com/v1" if cr_prov == "openai" else "https://api.anthropic.com/v1")
            critic_exec = HttpModelExecutor(
                api_key=critic_key,
                model=cr_model,
                base_url=cr_base,
                provider_type=cr_prov,
            )

    if creator_exec and critic_exec:
        return DualModelExecutor(creator_executor=creator_exec, critic_executor=critic_exec)
    return creator_exec or critic_exec


def resolve_executor(
    explicit_executor: Optional[ModelExecutor] = None,
    allow_fake_fallback: bool = True,
) -> ModelExecutor:
    """
    Resolves the active ModelExecutor:
    1. Returns explicit_executor if passed.
    2. Checks environment for live credentials / CLI provider.
    3. If neither is available and allow_fake_fallback is True, returns FakeModelExecutor.
    4. Otherwise, raises LiveProviderNotConfiguredError("LIVE_PROVIDER_NOT_CONFIGURED").
    """
    if explicit_executor is not None:
        return explicit_executor

    env_executor = create_model_executor_from_env()
    if env_executor is not None:
        return env_executor

    if allow_fake_fallback:
        return FakeModelExecutor()

    raise LiveProviderNotConfiguredError("LIVE_PROVIDER_NOT_CONFIGURED: No live model provider configured in environment.")
