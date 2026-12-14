"""Copy a finished original-side run so it can be judged again with the current trace code.

  python3 -I evaluation/scripts/harbor_parity/retrace_run.py --from par-f1-o1 --to par-f1-o1-rj

Every case of output/harbor_claude_code--claude-haiku-4-5--<from> is copied to
...--<to> without its verdicts (verifier*/), and agent.json's
trace.executionTrace is rebuilt from the case's own Claude Code log
(raw/claude-code.txt) and prompt with agents/harbor_claude_code.py's to_trace.
Nothing else changes, and the source run is not modified. Then judge the copy:

  run_parity_original.py --task ... --run-name <to> --phase judge --judge subscription ...

The Harbor side's counterpart is `harbor jobs regrade`, which re-runs the
verifier (grade.py, which rebuilds the trace itself) on a job's recorded
artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parents[2]
PREFIX = "harbor_claude_code--claude-haiku-4-5--"


def _agent_module():
    spec = importlib.util.spec_from_file_location("harbor_claude_code", EVAL / "src" / "agents" / "harbor_claude_code.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="run name to copy, e.g. par-f1-o1")
    ap.add_argument("--to", dest="dst", required=True, help="new run name, e.g. par-f1-o1-rj")
    a = ap.parse_args()
    src, dst = EVAL / "output" / (PREFIX + a.src), EVAL / "output" / (PREFIX + a.dst)
    if not src.is_dir():
        sys.exit(f"no run at {src}")
    if dst.exists():
        sys.exit(f"{dst} exists; not overwriting")
    to_trace = _agent_module().to_trace
    cases = sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith("."))
    for case in cases:
        out = dst / case.name
        shutil.copytree(case, out, ignore=lambda d, names: [n for n in names if d == str(case) and n.startswith("verifier")])
        agent_path = out / "agent.json"
        agent = json.loads(agent_path.read_text(encoding="utf-8"))
        log = out / "raw" / "claude-code.txt"
        trace = agent.get("trace") or {}
        if log.exists() and trace.get("executionTrace"):
            prompt = (trace.get("prompt") or {}).get("user") or ""
            trace["executionTrace"] = to_trace(log.read_text(encoding="utf-8", errors="replace"), prompt)
            agent_path.write_text(json.dumps(agent, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"copied {len(cases)} case(s) to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
