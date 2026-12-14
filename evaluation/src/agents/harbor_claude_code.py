"""Claude Code launched exactly as Harbor 0.26.0's ``claude-code`` agent launches it.

Used for the Harbor parity experiment: the original side runs upstream's own
pipeline (agent_runner: workspace copy, prompt wrapping, output collection,
judge) with this one agent module, so the only thing taken from Harbor is how
the agent itself is started.

Source of truth (harbor==0.26.0, harbor/agents/installed/):
  - claude_code.py ``ClaudeCode.run()``: env, setup command, run command.
  - claude_code.py ``_resolve_auth_env()`` / ``_model_alias_env()``: auth and
    the ANTHROPIC_DEFAULT_*_MODEL / CLAUDE_CODE_SUBAGENT_MODEL aliases.
  - base.py ``BaseInstalledAgent._exec()``: the ``set -o pipefail`` prefix.
  - environments/docker/docker_unix.py ``exec_shell_args()``: ``bash -c``.
evaluation/scripts/harbor_parity/test_identical_launch.py drives Harbor's own
ClaudeCode class with a recording environment and fails on any difference
between what Harbor would execute and what ``launch_plan()`` below returns.

Paths: with WSB_AGENT_LOGS_DIR=/logs/agent in the runner's environment (what
scripts/harbor_parity/run_parity_original.py sets since 2026-11-21), the stream
log and CLAUDE_CONFIG_DIR are Harbor's own paths, /logs/agent/claude-code.txt
and /logs/agent/sessions, and both are copied into ``<sandbox_dir>/raw`` after
the run. Without it, Harbor's /logs/agent is ``<sandbox_dir>/raw``. Harbor's
cwd /app is upstream's ``work_dir`` (exactly /app since 2026-11-21).

Credentials (api_provider, from the run config):
  - ``apiKey``: the only field that carries a secret. agent_runner removes it
    from the config it saves in agent_runner_report.json; any other field would
    be written there in plain text.
  - ``auth``: "api_key" (default) -> ANTHROPIC_API_KEY = apiKey and
    ANTHROPIC_BASE_URL = baseUrl, as Harbor sets them for ``--ae
    ANTHROPIC_API_KEY=... --ae ANTHROPIC_BASE_URL=...``. "oauth" (dev tests
    only) -> CLAUDE_CODE_OAUTH_TOKEN = apiKey, as Harbor sets it for ``--ae
    CLAUDE_CODE_OAUTH_TOKEN=...``.
The agent's environment is built from scratch: a fixed list of basic variables
(``BASE_ENV_NAMES``) plus Harbor's variables. Nothing else from this process's
environment (judge credentials, WSB_* values, upstream's WORKSPACE_BENCH_*
settings) reaches the agent.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from typing import Any, Dict, List, Optional

Json = Any

HARBOR_VERSION = "0.26.0"
CLAUDE_CODE_VERSION = "2.1.311"

# The variables a Harbor ``docker compose exec`` gives the agent besides its
# ``-e`` list: the task image's ENV (node:24-bookworm-slim base + the adapter
# Dockerfile: PATH, NODE_VERSION, YARN_VERSION, DEBIAN_FRONTEND, NODE_PATH) and
# the HOME/HOSTNAME Docker sets. Values come from this container.
BASE_ENV_NAMES = ("PATH", "HOME", "HOSTNAME", "NODE_PATH", "NODE_VERSION", "YARN_VERSION", "DEBIAN_FRONTEND")

# base.py BaseInstalledAgent._exec: every command is prefixed with this.
EXEC_PREFIX = "(set -o pipefail) 2>/dev/null && set -o pipefail; "

# claude_code.py ClaudeCode.run(): setup command with no config file, no task
# skills_dir, no memory_dir and no MCP servers (none are used by the adapter).
SETUP_COMMAND = (
    "mkdir -p $CLAUDE_CONFIG_DIR/debug $CLAUDE_CONFIG_DIR/projects/-app "
    "$CLAUDE_CONFIG_DIR/shell-snapshots $CLAUDE_CONFIG_DIR/statsig "
    "$CLAUDE_CONFIG_DIR/todos $CLAUDE_CONFIG_DIR/skills && "
    "if [ -d ~/.claude/skills ]; then "
    "cp -r ~/.claude/skills/. $CLAUDE_CONFIG_DIR/skills/ 2>/dev/null || true; "
    "fi"
)

# claude_code.py _model_alias_env(all_aliases=True).
MODEL_ALIAS_NAMES = (
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)


def run_command(*, instruction_var: str, log_path: str) -> str:
    """claude_code.py ClaudeCode.run(): the launch command (no --settings, no resume, default CLI flags)."""
    env_var = instruction_var.upper()
    return (
        'export PATH="$HOME/.local/bin:$PATH"; '
        f'{instruction_var}="${env_var}"; '
        f"unset {env_var}; "
        f'printf "%s" "${instruction_var}" | '
        f"claude --verbose --output-format=stream-json "
        f"--permission-mode=bypassPermissions "
        f"--print 2>&1 | tee "
        f"{log_path}"
    )


def harbor_env(*, api_provider: Dict[str, Json], config_dir: str) -> Dict[str, str]:
    """The ``env`` Harbor passes to the setup and run execs (claude_code.py run() + _resolve_auth_env())."""
    secret = str(api_provider.get("apiKey") or "").strip()
    auth = str(api_provider.get("auth") or "api_key").strip().lower()
    if auth not in {"api_key", "oauth"}:
        raise ValueError(f"api_provider.auth must be api_key or oauth, not {auth!r}")
    base_url = str(api_provider.get("baseUrl") or "").strip()
    model = str(api_provider.get("model") or "").strip()

    # _resolve_auth_env(): Anthropic provider, no Bedrock, no CLAUDE_FORCE_OAUTH.
    # Empty values are dropped; ANTHROPIC_AUTH_TOKEN is always set (to "").
    auth_env = {
        "ANTHROPIC_API_KEY": secret if auth == "api_key" else "",
        "ANTHROPIC_BASE_URL": base_url,
        "CLAUDE_CODE_OAUTH_TOKEN": secret if auth == "oauth" else "",
    }
    env = {k: v for k, v in auth_env.items() if v}
    env["ANTHROPIC_AUTH_TOKEN"] = ""

    # run()
    if model:
        env["ANTHROPIC_MODEL"] = model
    if "ANTHROPIC_BASE_URL" in env and "ANTHROPIC_MODEL" in env:
        for name in MODEL_ALIAS_NAMES:
            env[name] = env["ANTHROPIC_MODEL"]
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["IS_SANDBOX"] = "1"
    env["CLAUDE_CONFIG_DIR"] = config_dir
    return env


def base_env(source: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    src = os.environ if source is None else source
    return {k: src[k] for k in BASE_ENV_NAMES if k in src}


def launch_plan(*, prompt: str, sandbox_dir: str, api_provider: Dict[str, Json], source_env: Optional[Dict[str, str]] = None,
                logs_dir: Optional[str] = None) -> Dict[str, Json]:
    """Everything run() executes, without executing it (the identical-launch test compares this with Harbor).

    logs_dir: Harbor's /logs/agent; None puts it at <sandbox_dir>/raw."""
    raw_dir = os.path.join(os.path.abspath(sandbox_dir), "raw")
    logs = os.path.abspath(logs_dir) if logs_dir else raw_dir
    env = harbor_env(api_provider=api_provider, config_dir=os.path.join(logs, "sessions"))
    instruction_var = f"claude_code_instruction_{uuid.uuid4().hex}"
    run_env = {**env, instruction_var.upper(): prompt}
    basics = base_env(source_env)
    return {
        "raw_dir": raw_dir,
        "logs_dir": logs,
        "log_path": os.path.join(logs, "claude-code.txt"),
        "steps": [
            {"name": "setup", "command": SETUP_COMMAND, "harbor_env": env, "env": {**basics, **env}},
            {
                "name": "run",
                "command": run_command(instruction_var=instruction_var, log_path=os.path.join(logs, "claude-code.txt")),
                "harbor_env": run_env,
                "env": {**basics, **run_env},
            },
        ],
    }


# --- Copied verbatim from harbor-adapters @ d6126ac -------------------------
# src/workspacebench/src/workspacebench/task-template/tests/grade.py
# (stream_events, to_trace) and task-template/environment/collect_outputs.py
# (final_text): the Harbor side builds the judge's executionTrace from the same
# stream-json log with this exact code.


def stream_events(text: str):
    """The JSON objects in a stream-json log. Other lines (stderr is mixed in,
    and may hold a bare number, list or string) are skipped."""
    for line in text.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            yield e


def final_text(text: str) -> str:
    result = ""
    for e in stream_events(text):
        if e.get("type") == "result":
            result = e.get("result") or ""
    return result


def to_trace(text: str, prompt: str) -> list[dict]:
    """Claude Code stream-json -> upstream executionTrace (the fields the judge's snapshot reads).

    A tool call's output is stored the way upstream's Claude Code runner stores
    it (baselines/ClaudeCode.js, applyToolResultMessage): the tool_result
    block's raw content, a string or a list of content blocks. Upstream's judge
    snapshot (agent_as_a_judge.py, _build_trace_snapshot) keeps an output only
    if it is a dict, so this judge, like upstream's, sees each tool call's
    input but not its output.
    """
    events = [{"type": "text", "role": "user", "content": prompt, "timestamp": None}]
    pending = {}
    for e in stream_events(text):
        message = e.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        if not isinstance(blocks, list):
            continue
        if e.get("type") == "assistant":
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    events.append({"type": "text", "role": "assistant", "content": b.get("text", ""), "timestamp": None})
                elif b.get("type") == "tool_use":
                    ev = {
                        "type": "tool", "role": "tool", "tool": b.get("name"), "callID": b.get("id"),
                        "input": b.get("input") if isinstance(b.get("input"), dict) else {},
                        "output": {}, "timestamp": None,
                    }
                    if isinstance(b.get("id"), str):
                        pending[b["id"]] = ev
                    events.append(ev)
        elif e.get("type") == "user":
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("tool_use_id"), str) \
                        and b["tool_use_id"] in pending:
                    ev = pending[b["tool_use_id"]]
                    ev["output"] = b.get("content")
                    ev["isError"] = b.get("is_error") is True
    return events


# --- end of verbatim copy ---------------------------------------------------


def _last_result_event(text: str) -> Dict[str, Json]:
    last: Dict[str, Json] = {}
    for e in stream_events(text):
        if isinstance(e, dict) and e.get("type") == "result":
            last = e
    return last


def _kill_group(proc: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass


def _exec(command: str, *, env: Dict[str, str], cwd: str, stdout_path: str, stderr_path: str, deadline: Optional[float]) -> Optional[int]:
    """docker_unix.exec_shell_args: bash -c "<EXEC_PREFIX><command>". Returns the exit code, or None on timeout."""
    with open(stdout_path, "ab") as out, open(stderr_path, "ab") as err:
        proc = subprocess.Popen(
            ["bash", "-c", EXEC_PREFIX + command],
            cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True,
        )
        try:
            remaining = None if deadline is None else max(0.0, deadline - time.time())
            return proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return None


def run(
    *,
    prompt: str,
    work_dir: str,
    sandbox_dir: str,
    timeout_s: float,
    api_provider: Dict[str, Json],
    agent_id: Optional[str] = None,
) -> Dict[str, Json]:
    started = time.time()
    provider = api_provider if isinstance(api_provider, dict) else {}
    plan = launch_plan(prompt=str(prompt or ""), sandbox_dir=sandbox_dir, api_provider=provider,
                       logs_dir=os.environ.get("WSB_AGENT_LOGS_DIR") or None)
    raw_dir = plan["raw_dir"]
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(plan["logs_dir"], exist_ok=True)
    deadline = started + float(timeout_s) if isinstance(timeout_s, (int, float)) and timeout_s > 0 else None

    status, error = "ok", None
    for step in plan["steps"]:
        out_name = "setup.txt" if step["name"] == "setup" else "stdout.txt"
        code = _exec(
            step["command"], env=step["env"], cwd=os.path.abspath(work_dir),
            stdout_path=os.path.join(raw_dir, out_name), stderr_path=os.path.join(raw_dir, "stderr.txt"),
            deadline=deadline,
        )
        if code is None:
            status, error = "timeout", f"Timeout after {timeout_s}s"
            break
        if code != 0:
            status, error = "error", f"{step['name']} command exited with code {code}"
            break

    if plan["logs_dir"] != raw_dir:  # keep upstream's record complete: Harbor-path logs into raw/
        if os.path.exists(plan["log_path"]):
            shutil.copy2(plan["log_path"], os.path.join(raw_dir, "claude-code.txt"))
        sessions = os.path.join(plan["logs_dir"], "sessions")
        if os.path.isdir(sessions):
            shutil.copytree(sessions, os.path.join(raw_dir, "sessions"), symlinks=True, dirs_exist_ok=True)

    stream = ""
    if os.path.exists(plan["log_path"]):
        with open(plan["log_path"], "r", encoding="utf-8", errors="replace") as f:
            stream = f.read()
    result_event = _last_result_event(stream)
    if status == "error" and result_event.get("is_error"):
        error = f"{error}: {str(result_event.get('result') or result_event.get('subtype') or '')[:2000]}"

    usage = result_event.get("usage") if isinstance(result_event.get("usage"), dict) else {}
    prompt_tokens = usage.get("input_tokens") if isinstance(usage.get("input_tokens"), int) else 0
    completion_tokens = usage.get("output_tokens") if isinstance(usage.get("output_tokens"), int) else 0
    usage_total = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cache_read": usage.get("cache_read_input_tokens") if isinstance(usage.get("cache_read_input_tokens"), int) else 0,
        "cache_write": usage.get("cache_creation_input_tokens") if isinstance(usage.get("cache_creation_input_tokens"), int) else 0,
    }
    execution_trace = to_trace(stream, str(prompt or "")) if stream else []
    model = str(provider.get("model") or "") or None
    return {
        "status": status,
        "paths": [],  # Harbor's collect hook also passes no returned paths; the final text decides.
        "errorMessage": error,
        "trace": {
            "runner": "harbor_claude_code",
            "agentId": agent_id,
            "harborVersion": HARBOR_VERSION,
            "rawDir": raw_dir,
            "lastText": final_text(stream),
            "executionTrace": execution_trace,
            "llm": {"provider": "anthropic", "baseUrl": str(provider.get("baseUrl") or "") or None, "model": model},
            "usageTotal": usage_total,
            "totalCostUsd": result_event.get("total_cost_usd"),
        },
        "metrics": {
            "turns": result_event.get("num_turns") if isinstance(result_event.get("num_turns"), int) else None,
            "promptTokens": prompt_tokens,
            "completionTokens": completion_tokens,
            "totalTokens": prompt_tokens + completion_tokens,
        },
        "durationMs": int((time.time() - started) * 1000),
    }
