#!/usr/bin/env python3
"""Diff the prompt upstream gives the agent against the instruction the Harbor adapter gives it.

  python3 scripts/harbor_parity/prompt_check.py \
      --harbor-instruction <generated task>/instruction.md [--harbor-session <trial>/agent/sessions/projects/-app/<id>.jsonl] \
      --upstream-case output/harbor_claude_code--<model>--<run>/<task>

Upstream side: agent.json trace.prompt.user (what agent_runner passed to the
agent) and, if present, the first user message of the Claude Code session
(what the CLI actually received). Harbor side: instruction.md as Harbor reads it
(models/task/task.py strip_canary; no canary lines here) and, optionally, the
first user message of a Harbor trial's session. Prints every difference.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import os
import sys
from pathlib import Path


def first_user_message(jsonl: Path) -> str | None:
    for line in jsonl.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "user":
            c = (e.get("message") or {}).get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return None


def show_diff(a_name: str, a: str, b_name: str, b: str) -> int:
    if a == b:
        print(f"IDENTICAL: {a_name} == {b_name} ({len(a)} chars)")
        return 0
    diff = list(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True), a_name, b_name, n=0))
    print(f"DIFFERENT: {a_name} vs {b_name}")
    for line in diff:
        print("  " + line.rstrip("\n").replace("\r", "\\r") + ("" if line.endswith("\n") else "  <no newline at end>"))
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harbor-instruction", required=True)
    ap.add_argument("--harbor-session")
    ap.add_argument("--upstream-case", required=True)
    a = ap.parse_args()

    harbor = Path(a.harbor_instruction).read_text()
    case = Path(a.upstream_case)
    agent = json.loads((case / "agent.json").read_text())
    upstream = agent["trace"]["prompt"]["user"]
    work_dir = agent["workDir"]
    print(f"upstream work dir: {work_dir}")
    print(f"prompt language: {agent['trace']['prompt'].get('language')} ({agent['trace']['prompt'].get('languageSource')}), "
          f"promptTail: {agent['trace']['prompt'].get('promptTail')!r}\n")

    n = show_diff("harbor/instruction.md", harbor, "upstream/agent_runner prompt", upstream)
    mapped = upstream.replace(work_dir, "/app")
    print()
    n_mapped = show_diff("harbor/instruction.md", harbor, "upstream prompt with work dir -> /app", mapped)

    sessions = sorted(glob.glob(str(case / "raw" / "sessions" / "projects" / "*" / "*.jsonl")))
    if sessions:
        got = first_user_message(Path(sessions[0]))
        print()
        show_diff("upstream/agent_runner prompt", upstream, "upstream/claude session first user message", got or "")
    if a.harbor_session:
        got = first_user_message(Path(a.harbor_session))
        print()
        show_diff("harbor/instruction.md", harbor, "harbor/claude session first user message", got or "")
        if sessions:
            print()
            show_diff("harbor session message", got or "", "upstream session message, work dir -> /app",
                      (first_user_message(Path(sessions[0])) or "").replace(work_dir, "/app"))
    return 0 if n_mapped == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
