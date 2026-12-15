# Harbor parity: the original side

This branch (`harbor-parity`, on top of upstream `3fbd0f1`) runs the original side of the parity experiment for the
[Workspace-Bench Harbor adapter](https://github.com/harbor-index/adapters/tree/main/src/workspacebench). It uses
upstream's own pipeline (isolated task container, task view, prompt building, output collection,
`agent_as_a_judge.py`) and adds one agent, `src/agents/harbor_claude_code.py`, which starts Claude Code exactly as
Harbor 0.26.0's `claude-code` agent does. Results: the adapter's `parity_experiment.json`.

## What this branch changes

| Change | Files |
|---|---|
| Agent that launches Claude Code like Harbor (same install, command, env, setup; logs at `/logs/agent`, work folder `/app`) | `src/agents/harbor_claude_code.py` |
| Judge patches shared with the adapter (judge sees a copy of the case; Claude subscription auth) | `src/agent_as_a_judge.py`, `src/agents/claudecode.py` |
| Agent and judge images on top of upstream's image | `docker/Dockerfile.harbor-parity` (+ `.dockerignore`) |
| Version pins shared with the adapter's task image | `docker/Dockerfile`, `docker/pip-constraints.harbor-parity.txt`, `docker/office-runtime.package-lock.json` |
| Parity runner, judge entry point, tests, leak scanner | `scripts/harbor_parity/` |

## Setup

1. Images, from the repository root:
   ```bash
   docker compose -f evaluation/docker/docker-compose.yaml build workspace-bench        # workspace-bench:local
   docker build -f evaluation/docker/Dockerfile.harbor-parity --target judge -t workspace-bench:harbor-parity-judge .
   docker build -f evaluation/docker/Dockerfile.harbor-parity --target agent -t workspace-bench:harbor-parity .
   ```
2. The Harbor task image of each persona you run, tagged `wsb-env:en-<persona>-<anything>` (`research`,
   `backenddeveloper`, `logisticsmanager`, `operationsmanager`, `productmanager`). The runner copies the persona's
   workspace (`/app`, unpacked from the same pinned zip as on Harbor) from it into the Docker volume
   `wsb-orig-standard` once. Build it from any generated task of that persona:
   `docker build -t wsb-env:en-logisticsmanager-local <generated task>/environment`.
3. A parity folder (`$WSB_PARITY_HOME`, default: the folder that holds this checkout) with the English task set at
   `full_en_root/tasks/<id>/` (Hugging Face `Workspace-Bench/Workspace-Bench` @ `3491f9e`, `task_clean_en`).
4. Credential files (read from files only; never put on a command line): the agent's API key and base URL, and the
   judge's credential (a Claude subscription token, or an API key).

Check that the launch still matches Harbor's (no credentials used):

```bash
WSB_ADAPTER_DIR=/path/to/harbor-adapters uvx --from harbor==0.26.0 python evaluation/scripts/harbor_parity/test_identical_launch.py
```

## One parity run

The parity experiment ran the 50 tasks of the adapter's parity split (`uv run workspacebench --split parity`) in two
halves side by side, with a 4000 s agent timeout (the API proxy used for parity queues requests):

```bash
cd evaluation
uv run --script scripts/harbor_parity/run_parity_original.py --task en-003 --task en-013 ... \
    --run-name par-f1-o1 --timeout-sec 4000 \
    --agent-key-file <key file> --proxy-url-file <base URL file> \
    --judge subscription --judge-token-file <token file>
```

Each case lands in `evaluation/output/harbor_claude_code--claude-haiku-4-5--<run-name>/<task>/` (`agent.json`,
`raw/` with Claude Code's stream log, `output/`, `verifier/` with `reward.txt` and the judge's verdicts). Phase A runs
the agent in upstream's hardened task container; phase B runs the judge in a fresh container from the judge image.
`--phase judge` re-judges cases that have no verdict yet. `scan_secrets.py` checks every output at the end.

Failure rule used on both sides: agent timeouts and crashes are scored; API or infrastructure failures are rerun
(`--task <id> --overwrite`); judge failures are rerun with `--phase judge`, never scored 0.

`--agent-env harbor-image` is a diagnostic mode, not used for the reported runs: it runs phase A inside the Harbor
task image itself, started and installed the way a Harbor trial does it.

## Judging a run again

The counted runs were judged a second time on 2026-12-15, after `48e2866` changed the trace to store each tool's
output as upstream's Claude Code runner does (upstream's judge then leaves the outputs out of its snapshot, as it does
upstream). The agents were not run again. For each half of each run:

```bash
python3 -I evaluation/scripts/harbor_parity/retrace_run.py --from par-f1-o1 --to rj-f1-o1
cd evaluation
uv run --script scripts/harbor_parity/run_parity_original.py --task en-003 --task en-013 ... \
    --run-name rj-f1-o1 --phase judge --judge subscription --judge-token-file <token file>
```

`retrace_run.py` copies the run without its verdicts and rebuilds each case's trace from its own Claude Code log. The
Harbor side's counterpart is `harbor jobs regrade` of each Harbor run with the regenerated tasks. A judge attempt that
hits the subscription's usage limit writes no verdict; running the same `--phase judge` command after the reset judges
those cases again and keeps the failed attempt as `verifier.prevN`.
