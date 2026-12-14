"""Identical-by-construction test: Harbor 0.26.0's claude-code launch vs agents/harbor_claude_code.py.

Run on the host (fake credentials only; nothing is executed):
  uvx --from harbor==0.26.0 python evaluation/scripts/harbor_parity/test_identical_launch.py

It instantiates Harbor's own ClaudeCode agent (model claude-haiku-4-5,
version 2.1.311) with a recording environment that answers like the adapter's
task image before the agent is installed, runs setup() and run(), and compares:
  1. install: Harbor's root/agent install commands vs the RUN lines of
     evaluation/docker/Dockerfile.harbor-parity (byte for byte);
  2. setup and run commands: identical after mapping paths;
  3. the env of both execs (names and values, after applying the trial's
     agent env overlay): identical after mapping paths;
  4. stream_events and to_trace: verbatim copies of the adapter's grade.py;
     stream_events and final_text: of its collect_outputs.py;
  5. BASE_ENV_NAMES: the env names a Harbor exec in the adapter's task image
     carries besides its -e list (if that image is available locally).
Any difference fails. The only mapped differences are listed in PATH_MAP.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_ADAPTER_DIR = os.environ.get("WSB_ADAPTER_DIR")  # read before the WSB_* variables are cleared below

# Harbor reads credentials and options from os.environ; start from nothing.
for _k in list(os.environ):
    if _k.startswith(("ANTHROPIC_", "CLAUDE_", "AWS_", "WSB_")) or _k in {"MAX_THINKING_TOKENS", "DISABLE_PROMPT_CACHING"}:
        del os.environ[_k]

from harbor.agents.installed.claude_code import ClaudeCode  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402

EVAL = Path(__file__).resolve().parents[2]
MODULE = EVAL / "src" / "agents" / "harbor_claude_code.py"
DOCKERFILE = EVAL / "docker" / "Dockerfile.harbor-parity"
# The Harbor adapter's task template, for the grade.py comparison: set WSB_ADAPTER_DIR to a checkout of
# the Harbor adapters repository (the default is a sibling "harbor-adapters" checkout).
ADAPTER = Path(_ADAPTER_DIR or EVAL.parents[1] / "harbor-adapters") / "src/workspacebench/src/workspacebench/task-template"
GRADE_PY = ADAPTER / "tests" / "grade.py"
COLLECT_PY = ADAPTER / "environment" / "collect_outputs.py"
ADAPTER_IMAGE = "wsb-task:pm-en"  # the adapter's task image for this persona, if built locally

MODEL = "claude-haiku-4-5"
VERSION = "2.1.311"
SANDBOX = "/SANDBOX"
# Legitimate path differences, Harbor -> original side.
PATH_MAP = {"/logs/agent": f"{SANDBOX}/raw"}
INSTRUCTION = (
    "[Important Requirement 1: Working Directory]\nquotes \" ' `backticks` $HOME ${X} \\ back\\slash\n"
    "unicode: 中文 ✓\n\nlast line\n"
)
UUID_RE = re.compile(r"(claude_code_instruction_|CLAUDE_CODE_INSTRUCTION_)[0-9a-fA-F]{32}")

SCENARIOS = [
    {
        "name": "parity key + proxy",
        "harbor_extra_env": {"ANTHROPIC_API_KEY": "sk-ant-api03-FAKEKEY0123456789abcdef", "ANTHROPIC_BASE_URL": "http://host.docker.internal:18765"},
        "api_provider": {"auth": "api_key", "apiKey": "sk-ant-api03-FAKEKEY0123456789abcdef", "baseUrl": "http://host.docker.internal:18765", "model": MODEL},
    },
    {
        "name": "parity key + proxy URL with path and trailing slash",
        "harbor_extra_env": {"ANTHROPIC_API_KEY": "sk-ant-api03-FAKEKEY0123456789abcdef", "ANTHROPIC_BASE_URL": "https://proxy.example.com/anthropic/"},
        "api_provider": {"auth": "api_key", "apiKey": "sk-ant-api03-FAKEKEY0123456789abcdef", "baseUrl": "https://proxy.example.com/anthropic/", "model": MODEL},
    },
    {
        "name": "OAuth token (dev only)",
        "harbor_extra_env": {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-FAKETOKEN0123456789abcdef"},
        "api_provider": {"auth": "oauth", "apiKey": "sk-ant-oat01-FAKETOKEN0123456789abcdef", "baseUrl": "", "model": MODEL},
    },
]


class Result:
    def __init__(self, code: int, stdout: str = "", stderr: str = ""):
        self.return_code, self.stdout, self.stderr = code, stdout, stderr


class RecordingEnvironment:
    """Answers like the adapter's task image (node:24-bookworm-slim) before the agent install."""

    default_user = None

    def __init__(self):
        self.calls: list[dict] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append({"command": command, "cwd": cwd, "env": dict(env or {}), "user": user, "timeout_sec": timeout_sec})
        if "bootstrap.sh" in command:
            return Result(0, f"{VERSION} (Claude Code)\n")
        if command.endswith("claude --version"):  # version probe before install
            return Result(127, "", "claude: command not found")
        if command.startswith("command -v"):
            return Result(1 if "pgrep" in command else 0)  # only procps is missing (as in the real trial)
        if command.startswith("for manager in"):
            return Result(0, "apt-get")
        return Result(0)

    async def upload_file(self, *a, **k):
        raise AssertionError("unexpected upload")


def load_module():
    spec = importlib.util.spec_from_file_location("harbor_claude_code", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm(s: str) -> str:
    return UUID_RE.sub(lambda m: m.group(1) + "<uuid>", s)


def map_harbor(s: str) -> str:
    for a, b in PATH_MAP.items():
        s = s.replace(a, b)
    return norm(s)


def norm_env(env: dict, mapper) -> dict:
    return {mapper(k): mapper(v) for k, v in env.items()}


def harbor_calls(extra_env: dict):
    logs = Path(tempfile.mkdtemp(prefix="harbor-test-"))
    agent = ClaudeCode(logs_dir=logs, model_name=MODEL, version=VERSION, extra_env=dict(extra_env))
    env = RecordingEnvironment()

    async def go():
        await agent.setup(env)
        n_install = len(env.calls)
        await agent.run(INSTRUCTION, env, AgentContext())
        return n_install

    n_install = asyncio.run(go())
    # Trial wraps agent setup and run in environment.scoped_exec_env(agent.extra_env)
    # (harbor/trial/trial.py _setup_agent and the agent run), and _merge_env applies
    # persistent < per-exec < scoped (harbor/environments/base.py _merge_env).
    overlay = agent.extra_env
    for c in env.calls:
        c["effective_env"] = {**c["env"], **overlay}
    return env.calls[:n_install], env.calls[n_install:]


def dockerfile_runs() -> list[str]:
    out = []
    for line in DOCKERFILE.read_text().splitlines():
        if line.startswith("RUN ["):
            argv = json.loads(line[len("RUN "):])
            assert argv[:2] == ["bash", "-c"], argv
            out.append(argv[2])
    return out


def function_sources(path: Path, names: set[str]) -> dict[str, str]:
    src = path.read_text()
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}


def main() -> int:
    assert importlib.metadata.version("harbor") == "0.26.0", importlib.metadata.version("harbor")
    mod = load_module()
    failures: list[str] = []

    def check(ok: bool, what: str):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    # 1. install (same for every scenario; take the first)
    install, _ = harbor_calls(SCENARIOS[0]["harbor_extra_env"])
    # Read-only probes (version check, command -v, package-manager detection) change
    # nothing; every other setup exec must be a RUN line of the Dockerfile.
    probes = [c for c in install if c["command"].startswith(("command -v", "for manager in")) or c["command"].endswith("claude --version") and "bootstrap" not in c["command"]]
    changes = [c for c in install if c not in probes]
    print("Harbor setup probes (read-only):", [c["command"] for c in probes])
    print("Harbor setup commands that change the container:")
    for c in changes:
        print(f"  user={c['user']!r} env={sorted(c['env'])} :: {c['command']}")
    runs = dockerfile_runs()
    check([c["command"] for c in changes] == runs, "install: Dockerfile.harbor-parity RUN lines == Harbor's setup commands, byte for byte, same order")
    check([c["user"] for c in changes] == ["root", "root", None], "install: mkdir and procps as root, claude-code as the agent user (root in both images)")
    check(changes[1]["env"] == {"DEBIAN_FRONTEND": "noninteractive"}, "install: apt-get env is DEBIAN_FRONTEND=noninteractive (the base image ENV sets the same)")

    for sc in SCENARIOS:
        print(f"\n== scenario: {sc['name']}")
        _, agent_calls = harbor_calls(sc["harbor_extra_env"])
        check(len(agent_calls) == 2, f"[{sc['name']}] Harbor run() makes exactly 2 execs (setup, run)")
        plan = mod.launch_plan(prompt=INSTRUCTION, sandbox_dir=SANDBOX, api_provider=sc["api_provider"], source_env={})
        for hc, step in zip(agent_calls, plan["steps"]):
            name = step["name"]
            h_cmd = map_harbor(hc["command"])
            o_cmd = norm(mod.EXEC_PREFIX + step["command"])
            check(h_cmd == o_cmd, f"[{sc['name']}] {name}: command identical")
            if h_cmd != o_cmd:
                print("   harbor:", h_cmd, "\n   ours:  ", o_cmd)
            h_env = norm_env(hc["effective_env"], map_harbor)
            o_env = norm_env(step["harbor_env"], norm)
            check(sorted(h_env) == sorted(o_env), f"[{sc['name']}] {name}: env names identical ({len(h_env)})")
            diff = {k for k in set(h_env) | set(o_env) if h_env.get(k) != o_env.get(k)}
            check(not diff, f"[{sc['name']}] {name}: env values identical")
            for k in sorted(diff):
                print(f"   {k}: harbor={h_env.get(k)!r} ours={o_env.get(k)!r}")
            check(hc["cwd"] is None and hc["user"] is None, f"[{sc['name']}] {name}: Harbor execs in the image WORKDIR (/app) as the default user; ours run in work_dir as the container user")
            if name == "run":
                var = [k for k in hc["effective_env"] if k.startswith("CLAUDE_CODE_INSTRUCTION_")]
                ovar = [k for k in step["harbor_env"] if k.startswith("CLAUDE_CODE_INSTRUCTION_")]
                check(len(var) == len(ovar) == 1 and hc["effective_env"][var[0]] == step["harbor_env"][ovar[0]] == INSTRUCTION,
                      f"[{sc['name']}] run: instruction passed unchanged in CLAUDE_CODE_INSTRUCTION_<uuid>")
        print("   env names:", sorted(norm_env(agent_calls[-1]["effective_env"], map_harbor)))

    # 3b. Logs at Harbor's own /logs/agent (run_parity_original.py sets WSB_AGENT_LOGS_DIR since
    # 2026-11-21), so commands and env must match with no path mapping at all.
    for sc in SCENARIOS:
        _, agent_calls = harbor_calls(sc["harbor_extra_env"])
        plan = mod.launch_plan(prompt=INSTRUCTION, sandbox_dir=SANDBOX, api_provider=sc["api_provider"], source_env={},
                               logs_dir="/logs/agent")
        for hc, step in zip(agent_calls, plan["steps"]):
            same_cmd = norm(hc["command"]) == norm(mod.EXEC_PREFIX + step["command"])
            same_env = norm_env(hc["effective_env"], norm) == norm_env(step["harbor_env"], norm)
            check(same_cmd and same_env,
                  f"[{sc['name']}] {step['name']}: logs at /logs/agent: command and env identical, no path mapping")

    # 4. trace conversion copied verbatim
    for path, names in ((GRADE_PY, {"stream_events", "to_trace"}), (COLLECT_PY, {"stream_events", "final_text"})):
        a, b = function_sources(path, names), function_sources(MODULE, names)
        check(set(a) == names and a == b, f"{'/'.join(sorted(names))} are verbatim copies of the adapter's {path.name}")

    # 5. basic env names vs the adapter's task image
    try:
        out = subprocess.run(["docker", "image", "inspect", ADAPTER_IMAGE, "--format", "{{json .Config.Env}}"],
                             capture_output=True, text=True, check=True).stdout
        image_names = {e.split("=", 1)[0] for e in json.loads(out)} | {"HOME", "HOSTNAME"}
        check(image_names == set(mod.BASE_ENV_NAMES), f"BASE_ENV_NAMES == {ADAPTER_IMAGE} ENV names + HOME/HOSTNAME ({sorted(image_names)})")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"SKIP {ADAPTER_IMAGE} not available; BASE_ENV_NAMES not checked against it")

    print(f"\n{'FAILED: ' + str(len(failures)) if failures else 'ALL PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
