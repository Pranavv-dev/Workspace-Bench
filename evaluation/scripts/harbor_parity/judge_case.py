"""Phase B of the original-side parity run: judge one case in a fresh container.

The counterpart of the Harbor adapter's verifier (harbor-adapters @ d6126ac,
src/workspacebench/src/workspacebench/task-template/tests/grade.py). It runs in
the judge image (Dockerfile.harbor-parity, target ``judge``), whose judge code,
Claude Agent SDK install and judge config dir sit at the same paths as in the
Harbor task image (/opt/wsb/evaluation, /opt/wsb/judge-claude). The container
gets only:
  /tests/task          the task's metadata.json and data/ (read-only)
  /logs/wsb_collected  Phase A's output/, agent.json and metadata.json (read-only)
  /logs/verifier       where the results go
and only the judge credential in its environment.

Like grade.py it judges a copy of the case at /tmp/wsb-case (so the judge
prompt's taskId, taskDir and judge-view paths are the same on both sides, and
the judge's own config file, which holds the API key in parity-key mode, never
leaves the container), writes judge.yaml the way grade.py writes it, runs
upstream's agent_as_a_judge.evaluate_task with max_retries 3, and treats a judge that
produced no verdict as an error instead of a 0.

Differences from grade.py, both from upstream's own pipeline:
  - agent.json is the one upstream's agent_runner wrote in Phase A (grade.py
    builds a minimal one); the judge reads its workDir and trace.executionTrace.
  - the outputs are the ones upstream's agent_runner collected in Phase A.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

EVAL = Path("/opt/wsb/evaluation")
TASK = Path("/tests/task")
COLLECTED = Path("/logs/wsb_collected")
VERIFIER = Path("/logs/verifier")
CASE = Path("/tmp/wsb-case")

# As grade.py (harbor-adapters @ fbb1e37): upstream's evaluate_task on this one
# case, with the arguments its command line passes. Upstream's pipeline points
# the command line at a runs root, whose case folders it finds by their
# metadata.json; pointed at one case, it would take an output named
# metadata.json for a case of its own.
JUDGE_RUNNER = (
    "import sys; sys.path.insert(0, sys.argv[1]); import agent_as_a_judge; "
    "agent_as_a_judge.evaluate_task(sys.argv[2], eval_yaml_path=sys.argv[3], overwrite=True, max_retries=int(sys.argv[4]))"
)


def write_reward(value: float, details: dict) -> None:
    VERIFIER.mkdir(parents=True, exist_ok=True)
    (VERIFIER / "reward.txt").write_text(f"{value}\n")
    (VERIFIER / "grading.json").write_text(json.dumps(details, ensure_ascii=False, indent=2))


def main() -> int:
    # The task's full metadata (with rubrics), pointed at /tests/task like grade.py,
    # so the judge view's inputs/ is /tests/task/data.
    meta_path = TASK / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["__metadata_path"] = str(meta_path)

    agent_file = COLLECTED / "agent.json"
    if not agent_file.exists():
        print("no Phase A result (/logs/wsb_collected/agent.json missing)", file=sys.stderr)
        return 1
    agent = json.loads(agent_file.read_text())
    outputs = ((agent.get("trace") or {}).get("outputs") or {})
    manifest, method = outputs.get("outputManifest") or [], outputs.get("retrievalMethod")

    if CASE.exists():
        shutil.rmtree(CASE)
    CASE.mkdir(parents=True)
    if (COLLECTED / "output").exists():
        shutil.copytree(COLLECTED / "output", CASE / "output")
    else:
        (CASE / "output").mkdir()
    (CASE / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    shutil.copy(agent_file, CASE / "agent.json")

    # judge.yaml exactly as grade.py writes it.
    model = os.environ.get("JUDGE_MODEL") or "claude-sonnet-5-5"
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        key_line = 'apiKey: "__SUBSCRIPTION__"\n'
    else:
        key_line = 'apiKey: "${ANTHROPIC_API_KEY}"\n'
    (CASE / "judge.yaml").write_text(
        f'model_name: "{model}"\n'
        f'model: "{model}"\n'
        'baseUrl: "${ANTHROPIC_BASE_URL:-https://api.anthropic.com}"\n'
        + key_line
    )
    env = dict(os.environ, WORKSPACE_BENCH_CLAUDE_CONFIG_DIR="/opt/wsb/judge-claude")
    retries = os.environ.get("JUDGE_MAX_RETRIES", "3")
    proc = subprocess.run(
        [sys.executable, "-u", "-c", JUDGE_RUNNER, str(EVAL / "src"), str(CASE), str(CASE / "judge.yaml"), retries],
        env=env, capture_output=True, text=True,
    )
    VERIFIER.mkdir(parents=True, exist_ok=True)
    (VERIFIER / "judge_stdout.txt").write_text(proc.stdout[-200000:])
    (VERIFIER / "judge_stderr.txt").write_text(proc.stderr[-200000:])

    for extra in glob.glob(str(CASE / "dependency_graph--*.json")):
        shutil.copy(extra, VERIFIER / "dependency_graph.json")
    found = glob.glob(str(CASE / "rubrics_judge--*.json"))
    if not found:
        print("judge wrote no result", file=sys.stderr)
        return 1
    result = json.loads(Path(found[0]).read_text())
    shutil.copy(found[0], VERIFIER / "rubrics_judge.json")
    s = result.get("summary") or {}
    total = int(s.get("total") or 0)
    if total == 0:
        print("judge result has no rubrics", file=sys.stderr)
        return 1
    # Upstream fills every rubric with this evidence when no attempt produced a verdict.
    rows = result.get("rubrics") or []
    if all(str(r.get("evidence") or "").startswith("ClaudeCode judge failed") for r in rows):
        print(f"judge failed every attempt: {(result.get('judge') or {}).get('error')}", file=sys.stderr)
        return 1
    reward = int(s.get("passed") or 0) / total
    write_reward(reward, {
        "passed": s.get("passed"), "total": total, "judge_error": (result.get("judge") or {}).get("error"),
        "outputs": [m.get("outputPath") for m in manifest], "retrieval": method,
    })
    print(f"reward {reward:.4f} ({s.get('passed')}/{total})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
