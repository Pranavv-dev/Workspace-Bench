#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml", "tqdm"]
# ///
"""Fake-key routing tests for run_parity_original.py (en-388, canary credentials, local mock API).

  uv run --script scripts/harbor_parity/test_routing.py --mock /path/to/mock.py --canary-dir DIR

--canary-dir holds three fake sk-ant-... canaries (files agent_key, judge_key,
judge_token). The mock (python3 -I mock.py <port> <log>) logs which credential
and model reached it and answers 401; containers reach it at
host.docker.internal. Tests:
  T1 agent on the fake parity key reaches only the mock, with only that key;
  T2 judge in parity-key mode reaches only the mock, with only its key;
  T3 judge in subscription mode never reaches the mock;
  T4 the judge token never appears in the agent container: a probe in place of
     the claude binary (reached through the real agent_runner ->
     harbor_claude_code -> bash path) checks its own env and every
     /proc/*/environ in the container for each canary;
  T5 scan_secrets.py over every output: no canary, no key-shaped string.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_parity_original as rpo  # noqa: E402

PROBE = r'''#!/usr/bin/env python3
# Stands in for the claude binary: reports which canaries are visible, never their values.
import glob, hashlib, json, os, sys
needles = json.load(open("/probe/needles.json"))
def scan(blob):
    return {k: any(x.encode() in blob for x in (v, v[:24], v[-16:])) for k, v in needles.items()}
own = open("/proc/self/environ", "rb").read()
procs = {}
for p in sorted(glob.glob("/proc/[0-9]*")):
    try:
        blob = open(p + "/environ", "rb").read()
        cmd = open(p + "/cmdline", "rb").read().replace(b"\0", b" ")[:100].decode(errors="replace")
        procs[p] = {"cmd": cmd, "hits": scan(blob)}
    except Exception as e:
        procs[p] = {"error": type(e).__name__}
stdin = sys.stdin.buffer.read()
public = ["PATH", "HOME", "HOSTNAME", "NODE_PATH", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
          "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
          "CLAUDE_CODE_SUBAGENT_MODEL", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "IS_SANDBOX", "CLAUDE_CONFIG_DIR"]
report = {
    "self_env_names": sorted(e.split(b"=", 1)[0].decode() for e in own.split(b"\0") if e),
    "self_hits": scan(own),
    "anthropic_auth_token_is_empty": os.environ.get("ANTHROPIC_AUTH_TOKEN") == "",
    "public_env": {k: os.environ.get(k) for k in public},
    "processes": procs,
    "stdin_sha256": hashlib.sha256(stdin).hexdigest(),
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
}
with open(os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "..", "probe_report.json"), "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "[]", "num_turns": 0,
                  "usage": {"input_tokens": 0, "output_tokens": 0}}))
'''


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def mock_lines(log):
    return [json.loads(x) for x in Path(log).read_text().splitlines()] if Path(log).exists() else []


def creds(rec):
    out = set()
    if rec.get("x-api-key"):
        out.add(rec["x-api-key"])
    auth = rec.get("authorization") or ""
    if auth:
        out.add(auth.split(" ", 1)[-1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", required=True)
    ap.add_argument("--canary-dir", required=True)
    ap.add_argument("--task", default="en-388")
    a = ap.parse_args()
    cd = Path(a.canary_dir)
    can = {k: (cd / k).read_text().strip() for k in ("agent_key", "judge_key", "judge_token")}
    ts = time.strftime("%Y%m%d-%H%M%S")
    work = cd / f"routing-{ts}"
    work.mkdir()
    port = free_port()
    url = f"http://host.docker.internal:{port}"
    (work / "proxy_url").write_text(url + "\n")
    log = work / "mock.log"
    mock = subprocess.Popen([sys.executable, "-I", a.mock, str(port), str(log)])
    time.sleep(1.0)
    results = {}

    def check(name, ok, detail=""):
        results[name] = ok
        print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)

    def label(seen):  # names only: never print a credential, not even a canary prefix
        names = {v: k for k, v in can.items()}
        return ", ".join(sorted(names.get(c, "UNKNOWN") for c in seen)) or "none"

    def window(fn):
        n0 = len(mock_lines(log))
        rc = fn()
        return rc, mock_lines(log)[n0:]

    def run_args(*extra):
        return ["--task", a.task, "--proxy-url-file", str(work / "proxy_url"), *extra]

    tid = rpo.task_id_of(a.task)
    try:
        # T1: agent on the fake parity key
        run1 = f"rt-agent-{ts}"
        rc, w1 = window(lambda: rpo.main(run_args("--run-name", run1, "--phase", "agent", "--agent-auth", "paritykey",
                                                  "--agent-key-file", str(cd / "agent_key"), "--judge", "subscription",
                                                  "--judge-token-file", str(cd / "judge_token"))))
        keyed = [r for r in w1 if creds(r)]
        seen = set().union(*(creds(r) for r in w1)) if w1 else set()
        models = sorted({r.get("model") for r in keyed if r.get("model")})
        check("T1 agent on parity key reaches the mock", len(keyed) > 0, f"{len(w1)} requests, {len(keyed)} with a credential, models {models}")
        check("T1 every credentialed agent request carries the agent canary only", seen == {can["agent_key"]},
              "credentials seen: " + label(seen))
        check("T1 agent model is claude-haiku-4-5", models and all(m.startswith("claude-haiku-4-5") for m in models), str(models))
        case = rpo.EVAL / "output" / f"{rpo.AGENT_NAME}--claude-haiku-4-5--{run1}" / tid
        agent = json.loads((case / "agent.json").read_text())
        check("T1 agent_runner recorded the run (401 from the mock -> runner error)", agent.get("runnerStatus") == "error",
              f"status={agent.get('status')} runner={agent.get('runnerStatus')} err={str(agent.get('errorMessage'))[:120]}")

        # T3: judge in subscription mode (fake plan token) never reaches the mock
        rc, w3 = window(lambda: rpo.main(run_args("--run-name", run1, "--phase", "judge", "--judge", "subscription",
                                                  "--judge-token-file", str(cd / "judge_token"))))
        rj = case / "verifier" / "rubrics_judge.json"
        err = (json.loads(rj.read_text()).get("judge") or {}).get("error") if rj.exists() else None
        check("T3 judge on subscription token sends nothing to the mock", len(w3) == 0, f"{len(w3)} requests")
        check("T3 judge did run and was refused upstream (fake token)", bool(err), str(err)[:160])

        # T2: judge in parity-key mode (judge canary as the key) reaches only the mock
        rc, w2 = window(lambda: rpo.main(run_args("--run-name", run1, "--phase", "judge", "--judge", "paritykey",
                                                  "--agent-key-file", str(cd / "judge_key"))))
        keyed2 = [r for r in w2 if creds(r)]
        seen2 = set().union(*(creds(r) for r in w2)) if w2 else set()
        models2 = sorted({r.get("model") for r in keyed2 if r.get("model")})
        check("T2 judge on parity key reaches the mock", len(keyed2) > 0, f"{len(w2)} requests, models {models2}")
        check("T2 every credentialed judge request carries the judge canary only", seen2 == {can["judge_key"]},
              "credentials seen: " + label(seen2))

        # T4: env probe in place of the claude binary; judge token loaded for Phase B
        run4 = f"rt-probe-{ts}"
        probe_dir = work / "probe"
        probe_dir.mkdir()
        (probe_dir / "claude").write_text(PROBE)
        (probe_dir / "claude").chmod(0o755)
        (probe_dir / "needles.json").write_text(json.dumps(can))
        image_path = "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

        def probe(_tid):
            return {"extra_volumes": [(probe_dir, "/probe", "ro")], "extra_service_env": {"PATH": "/probe:" + image_path}}

        args4 = rpo.parse_args(run_args("--run-name", run4, "--phase", "all", "--agent-auth", "paritykey",
                                        "--agent-key-file", str(cd / "agent_key"), "--judge", "subscription",
                                        "--judge-token-file", str(cd / "judge_token")))
        rc, w4 = window(lambda: rpo.execute(args4, probe=probe))
        case4 = rpo.EVAL / "output" / f"{rpo.AGENT_NAME}--claude-haiku-4-5--{run4}" / tid
        rep = json.loads((case4 / "raw" / "probe_report.json").read_text())
        agent4 = json.loads((case4 / "agent.json").read_text())
        check("T4 the agent process sees its own key (positive control)", rep["self_hits"]["agent_key"] is True)
        check("T4 the agent process env has no judge token / judge key", not rep["self_hits"]["judge_token"] and not rep["self_hits"]["judge_key"])
        unreadable = [p for p, v in rep["processes"].items() if "error" in v]
        leaks = [p for p, v in rep["processes"].items() if v.get("hits", {}).get("judge_token") or v.get("hits", {}).get("judge_key")]
        check("T4 no process in the agent container has the judge token or judge key in its env",
              not leaks and not unreadable, f"{len(rep['processes'])} processes, unreadable {unreadable}, leaks {leaks}")
        sys.path.insert(0, str(rpo.EVAL / "src" / "agents"))
        import harbor_claude_code as hcc  # noqa: E402
        expected = set(hcc.BASE_ENV_NAMES) | set(hcc.harbor_env(api_provider={"auth": "api_key", "apiKey": "x", "baseUrl": url,
                                                                              "model": "claude-haiku-4-5"}, config_dir="/x")) | {"PWD", "SHLVL", "_"}
        got = set(rep["self_env_names"])
        check("T4 agent env names = BASE_ENV_NAMES + Harbor's env (+ bash's PWD/SHLVL/_)", got == expected,
              f"extra {sorted(got - expected)} missing {sorted(expected - got)}")
        check("T4 ANTHROPIC_AUTH_TOKEN is set and empty, as Harbor sets it", rep["anthropic_auth_token_is_empty"])
        check("T4 agent ANTHROPIC_BASE_URL is the proxy URL", rep["public_env"]["ANTHROPIC_BASE_URL"] == url)
        prompt = (agent4.get("trace") or {}).get("prompt", {}).get("user") or ""
        check("T4 the instruction reached the agent's stdin byte for byte",
              rep["stdin_sha256"] == hashlib.sha256(prompt.encode()).hexdigest() and len(prompt) > 100)
        check("T4 claude argv is Harbor's", rep["argv"] == ["--verbose", "--output-format=stream-json", "--permission-mode=bypassPermissions", "--print"], str(rep["argv"]))
        check("T4 the probe run sent nothing to the mock", len(w4) == 0, f"{len(w4)} requests")
        print("   agent env names:", rep["self_env_names"])
        print("   agent public env:", json.dumps(rep["public_env"]))

        # T5: scan every output of these runs
        metas = {tid: json.loads((rpo.EVAL / "tasks" / tid / "metadata.json").read_text())}
        roots = []
        for r in (run1, run4):
            roots += rpo.scan_targets(rpo.EVAL / "output" / f"{rpo.AGENT_NAME}--claude-haiku-4-5--{r}", metas)
            roots.append(rpo.EVAL / ".generated" / "harbor_parity" / r)
        scan = [sys.executable, "-I", str(rpo.SCANNER), *map(str, roots), "--url", url]
        for k in can:
            scan += ["--secret-file", str(cd / k)]
        p = subprocess.run(scan, capture_output=True, text=True)
        print("   " + p.stdout.strip().replace("\n", "\n   "))
        check("T5 canary scan of all outputs is clean", p.returncode == 0)
        all_mock = mock_lines(log)
        bad = [r for r in all_mock if creds(r) - {can["agent_key"], can["judge_key"]}]
        check("T5 the mock never saw the judge plan token or any other credential", not bad and not any(can["judge_token"] in json.dumps(r) for r in all_mock))
    finally:
        mock.terminate()
    (work / "results.json").write_text(json.dumps(results, indent=2))
    print("\nALL PASS" if all(results.values()) else f"\nFAILED: {[k for k, v in results.items() if not v]}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
