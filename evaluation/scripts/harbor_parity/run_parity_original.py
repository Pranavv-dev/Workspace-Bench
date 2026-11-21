#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml", "tqdm"]
# ///
"""Original side of the Harbor parity run: upstream's pipeline, agent launched as Harbor 0.26.0 launches it.

Two phases per task, symmetric with a Harbor trial (agent container, then a
separate verifier container):

Phase A (agent): upstream's task_container_entry.py -> agent_runner.py in a
  fresh ``workspace-bench-task`` container (upstream's hardened per-task
  Compose service, ``docker compose run --rm``) on the agent image
  (Dockerfile.harbor-parity, target agent). Agent: agents/harbor_claude_code.py,
  working in /app (a per-case copy of the standard workspace) with its logs at
  /logs/agent, the same paths as on Harbor (see APP).
  eval_while_running is off. The task view, mounts and metadata restore are
  upstream's run_isolated_benchmark.py helpers. The container gets ONLY the
  agent credential (WSB_AGENT_KEY) and, with a parity key, the proxy URL
  (WSB_PROXY_URL).
Phase B (judge): judge_case.py in a fresh container from the judge image
  (target judge): upstream's agent_as_a_judge.py --max-retries 3, judge.yaml as
  the adapter's grade.py writes it. The container gets ONLY the judge
  credential: CLAUDE_CODE_OAUTH_TOKEN (--judge subscription) or
  ANTHROPIC_API_KEY + ANTHROPIC_BASE_URL (--judge paritykey).

Credentials are read from files, held in this process, and handed to the
docker CLI's environment; containers receive them with ``-e NAME`` (no value),
so no key is on a command line, in a compose env_file/.env, or in any file.
The run config holds only ${WSB_*} templates. Like the Harbor-side
run_parity.py, this refuses to start if a credential variable is exported or a
.env file Compose would load exists, and in parity-key mode it fails closed
without a proxy URL. scan_secrets.py runs over every output at the end.

Run config: language from the task (en), upstream's prompt head/tail (none
for en, as build_run_config.py writes them), timeout 2000 s,
task_target_output_dir model_output. Task data: the full English set at HF
3491f9e (the adapter's source), staged as evaluation/tasks (dataset "full").

Usage (from evaluation/):
  uv run --script scripts/harbor_parity/run_parity_original.py --task en-388 --run-name parity-r1 \
      --agent-key-file ~/.config/workspacebench/parity_key --proxy-url-file ~/.config/workspacebench/proxy_url \
      --judge subscription --judge-token-file ~/.config/workspacebench/claude_oauth_token
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1]
REPO = EVAL.parent
# Parity working folder (task sources, generated Harbor parity tasks): $WSB_PARITY_HOME, or the folder
# that holds this repository checkout. See README.md next to this file.
STUDY = Path(os.environ.get("WSB_PARITY_HOME") or REPO.parent)
SCANNER = HERE / "scan_secrets.py"
COMPOSE = EVAL / "docker" / "docker-compose.yaml"
COMPOSE_PARITY = EVAL / "docker" / "docker-compose.harbor-parity.yaml"
AGENT_IMAGE = "workspace-bench:harbor-parity"
JUDGE_IMAGE = "workspace-bench:harbor-parity-judge"
AGENT_NAME = "harbor_claude_code"
# Workspaces on a Linux filesystem (user decision 2026-11-20): macOS folders list files in a
# different order and are case-insensitive, so the same `find | head` showed an agent different
# files than on Harbor. Each persona's standard workspace is copied once from its Harbor task
# image (/app, unpacked from the same zip) into this Docker volume; each case writes into its
# own volume, where upstream's `cp -a --reflink=auto` makes the workdir as an instant copy.
STD_VOLUME = "wsb-orig-standard"
PERSONA_SLUG = {"Researcher": "research", "Backend Developer": "backenddeveloper", "Logistics Manager": "logisticsmanager",
                "Operations Manager": "operationsmanager", "Product Manager": "productmanager"}
C_REPO = Path("/workspace/Workspace-Bench")
C_EVAL = C_REPO / "evaluation"
# Work folder and agent logs at Harbor's paths (parity audit 2026-11-21, user OK; parity/audit/AUDIT.md
# A1-A3). The per-case folder <case>/workdir inside the repo checkout put a 104-character path into the
# prompt and every tool call, and made Claude Code report a git repository (the empty .git mount) with a
# gitStatus block; CLAUDE_CONFIG_DIR under <case>/raw changed the memory path in the system prompt. Now
# the agent works in /app, a per-case copy of the standard workspace made with upstream's own
# `cp -a --reflink=auto`, in agent_runner's non-parallel mode (work_dir straight from fs_map), and logs
# to /logs/agent. Upstream's sandbox (read-only root, tmpfs HOME, no capabilities, PID limit) is unchanged.
APP = "/app"
AGENT_LOGS_DIR = "/logs/agent"
# Diagnostic only (user OK 2026-11-21, after run f1 stayed below Harbor's range): --agent-env harbor-image
# runs Phase A the way the GDP.pdf parity fork ran its original side, in the Harbor task's own prebuilt
# image, started, sized and installed as a Harbor 0.26.0 trial and nothing else, to test whether
# upstream's sandbox (the default here) explains the remaining gap. Upstream's code and this run's files
# are mounted under H_EVAL, outside /app.
H_EVAL = Path("/opt/wsb-original/evaluation")
H_GEN_REL = Path(".generated") / "run"
HARBOR_DATASET = STUDY / "datasets" / "run_parity50"
DOCKERFILE_PARITY = EVAL / "docker" / "Dockerfile.harbor-parity"
BLOCKED = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN",
           "CLAUDE_FORCE_OAUTH", "WSB_AGENT_KEY", "WSB_PROXY_URL", "WSB_JUDGE_TOKEN"]
# Harbor verifier/environment resources from the adapter's task.toml.
JUDGE_CPUS, JUDGE_MEMORY = "2", "8192m"
# Files the judge image must hold exactly as this checkout has them.
JUDGE_FILES = ["src/agent_as_a_judge.py", "src/agent_eval.py", "src/agents/claudecode.py",
               "baselines/ClaudeCode.js", "package-lock.json", "scripts/harbor_parity/judge_case.py"]


def die(msg):
    sys.exit(f"run_parity_original: {msg}")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(EVAL / "src"))
rib = _load("run_isolated_benchmark", EVAL / "scripts" / "run_isolated_benchmark.py")  # upstream
brc = _load("build_run_config", EVAL / "scripts" / "build_run_config.py")  # upstream
dha = _load("download_hf_assets", EVAL / "scripts" / "download_hf_assets.py")  # upstream
fsu = _load("filesys_utils", EVAL / "src" / "filesys_utils.py")  # upstream


def read_secret(path, what):
    p = Path(path).expanduser()
    if not p.is_file():
        die(f"{what} file not found: {p}")
    v = p.read_text().strip()
    if len(v) < 20:
        die(f"{what} file looks empty")
    return v


def env_files():
    cands = [EVAL / ".env", EVAL / "docker" / ".env", REPO / ".env", Path.cwd() / ".env", Path.cwd() / ".env.local"]
    return sorted({str(p) for p in cands if p.exists()})


def run(cmd, *, env=None, log=None, check=False, capture=False):
    if log is not None:
        with open(log, "ab") as f:
            p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        p = subprocess.run(cmd, env=env, capture_output=capture, text=True)
    if check and p.returncode != 0:
        die(f"command failed ({p.returncode}): {' '.join(map(str, cmd[:6]))} ...")
    return p


def image_id(name):
    p = subprocess.run(["docker", "image", "inspect", "--format={{.Id}}", name], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def check_judge_image():
    """The judge image must carry this checkout's judge code (it is copied in at build time)."""
    want = {f: hashlib.sha256((EVAL / f).read_bytes()).hexdigest() for f in JUDGE_FILES}
    paths = [f"/opt/wsb/evaluation/{f}" if not f.endswith("judge_case.py") else "/opt/wsb/judge_case.py" for f in JUDGE_FILES]
    out = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "sha256sum", JUDGE_IMAGE, *paths], capture=True)
    got = {}
    for line, f in zip(out.stdout.splitlines(), JUDGE_FILES):
        got[f] = line.split()[0]
    bad = [f for f in JUDGE_FILES if got.get(f) != want[f]]
    if bad:
        die(f"{JUDGE_IMAGE} is stale for {', '.join(bad)}; rebuild it (see Dockerfile.harbor-parity)")


def task_id_of(name):
    """en-004 / 004 / 4 -> "4": upstream's task folders have no leading zeros."""
    s = str(name).strip()
    s = s[3:] if s.startswith(("en-", "cn-")) else s
    return str(int(s)) if s.isdigit() else s


def prepare_data(task_ids, tasks_source, workspaces_root):
    """Stage upstream's expected layout: evaluation/tasks (full set) and evaluation/filesys/<role>_{raw,standard}."""
    tasks = EVAL / "tasks"
    if not tasks.exists():
        if not Path(tasks_source).is_dir():
            die(f"tasks source not found: {tasks_source}")
        run(["cp", "-cR", str(Path(tasks_source)), str(tasks)], check=True)  # APFS clone of the full set
    metas = {}
    for tid in task_ids:
        src, dst = Path(tasks_source) / tid, tasks / tid
        if not (dst / "metadata.json").is_file():
            die(f"task {tid} not in {tasks}")
        cmp = filecmp.dircmp(src, dst)
        if not filecmp.cmp(src / "metadata.json", dst / "metadata.json", shallow=False) or \
                filecmp.dircmp(src / "data", dst / "data").diff_files or cmp.left_only or cmp.right_only:
            die(f"evaluation/tasks/{tid} differs from {src}")
        metas[tid] = json.loads((dst / "metadata.json").read_text())

    # The task containers read the workspaces from the Linux volume STD_VOLUME (ensure_standard_volume),
    # mounted over evaluation/filesys; host copies under evaluation/filesys are no longer staged.
    return metas
    filesys = EVAL / "filesys"
    marker = filesys / dha.LANGUAGE_MARKER
    if marker.exists() and marker.read_text().strip() != "en":
        die(f"{filesys} holds {marker.read_text().strip()} workspaces; this runner is for en")
    marker.write_text("en\n")
    for tid, meta in metas.items():
        role = meta.get("file_system")
        prefix = brc.ROLE_DIRS[role]
        raw, standard = filesys / f"{prefix}_raw", filesys / f"{prefix}_standard"
        if not raw.exists():
            names = dha.WORKSPACE_EXTRACTED_DIR_CANDIDATES[f"{prefix}_raw"]
            found = [Path(workspaces_root) / n for n in names if (Path(workspaces_root) / n).is_dir()]
            if not found:
                die(f"no workspace for {prefix}_raw under {workspaces_root}")
            run(["cp", "-cR", str(found[0]), str(raw)], check=True)
        if not standard.exists():
            print(f"building {standard.name} with upstream filesys_utils.make_filesys ...", flush=True)
            # make_filesys starts with shutil.copytree(raw, standard). On macOS do that one
            # copy as an APFS clone (cp -c): same bytes, no extra disk (Researcher is 18 GB).
            orig_copytree = shutil.copytree

            def clone_copytree(src, dst, *args, **kwargs):
                if sys.platform == "darwin" and not args and not kwargs:
                    run(["cp", "-cR", str(src), str(dst)], check=True)
                    return dst
                return orig_copytree(src, dst, *args, **kwargs)

            shutil.copytree = clone_copytree
            try:
                fsu.make_filesys(raw_work_dir=str(raw), standard_work_dir=str(standard), role=role, task_dir=str(tasks))
            finally:
                shutil.copytree = orig_copytree
    return metas


def run_config(*, run_name, model, timeout_sec, agent_auth, task_id, fs_map_rel, eval_root=C_EVAL):
    """The fields scripts/build_run_config.py writes, for agent harbor_claude_code."""
    api_provider = {
        "provider_type": "anthropic",
        "baseUrl": "${WSB_PROXY_URL}" if agent_auth == "paritykey" else "",
        "model": model,
        "apiKey": "${WSB_AGENT_KEY}",
        "auth": "api_key" if agent_auth == "paritykey" else "oauth",
    }
    return {
        "agent_name": AGENT_NAME,
        "model_name": model,
        "run_name": run_name,
        "task_path": str(eval_root / "tasks"),
        "output_dir": str(eval_root / "output"),
        "fs_map_file": str(eval_root / fs_map_rel),
        "prompt_language": "auto",
        "prompt_head": None,
        "prompt_tail": None,
        "prompt_head_by_language": {"en": None, "cn": None},
        "prompt_tail_by_language": {"en": None, "cn": None},
        "timeout_sec": float(timeout_sec),
        "task_target_output_dir": "model_output",
        # One task per container. task_parallel=false: agent_runner works directly
        # in the fs_map work_dir, which is /app (phase_a mounts a fresh per-case
        # copy of the standard workspace there). true would make its own copy at
        # <case>/workdir inside the repo checkout (runs r1-r4 of 2026-11-20/21).
        "task_parallel": False,
        "task_parallel_workers": 1,
        "task_workdir_cleanup": "failed",
        "task_isolation": "container",
        "task_resources": dict(rib.DEFAULT_RESOURCES),
        "eval_while_running": False,
        "eval_yaml": "runs/judge.yaml",
        "api_provider": api_provider,
        "task_ids": [task_id],
    }


def compose_cmd(command, *, name, service_env, secret_names, volumes, quota):
    """run_isolated_benchmark._compose_command plus the parity override and name-only -e for secrets."""
    out = ["docker", "compose", "-f", str(COMPOSE), "-f", str(COMPOSE_PARITY)]
    if quota:
        out += ["-f", str(rib._storage_quota_override(COMPOSE))]
    out += ["run", "--rm", "--no-deps", "--name", name]
    for k, v in sorted(service_env.items()):
        out += ["-e", f"{k}={v}"]
    for k in secret_names:
        out += ["-e", k]
    for src, dst, mode in volumes:
        src = str(src)
        out += ["-v", f"{src[len('volume:'):] if src.startswith('volume:') else Path(src).resolve()}:{dst}:{mode}"]
    return out + ["workspace-bench-task", *command]


def _harbor_image(persona):
    slug = PERSONA_SLUG[persona]
    tags = [t for t in run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture=True).stdout.split()
            if t.startswith(f"wsb-env:en-{slug}-")]
    if len(tags) != 1:
        die(f"need exactly one Harbor image wsb-env:en-{slug}-*, found {tags}")
    return tags[0]


def _in_volume(cmd, *, image=AGENT_IMAGE, extra=()):
    return run(["docker", "run", "--rm", "--network", "none", "-v", f"{STD_VOLUME}:/v", *extra, "--entrypoint", "bash", image, "-c", cmd],
               capture=True)


def ensure_standard_volume(metas):
    """Copy each needed persona workspace from its Harbor image into STD_VOLUME (once per image)."""
    run(["docker", "volume", "create", STD_VOLUME], capture=True)
    needed = {}
    for meta in metas.values():
        needed[brc.ROLE_DIRS[meta["file_system"]]] = meta["persona"]
    for prefix, persona in sorted(needed.items()):
        img = _harbor_image(persona)
        iid = image_id(img)
        if _in_volume(f"cat /v/.stamp-{prefix} 2>/dev/null").stdout.strip() == iid:
            continue
        dst = f"/v/{prefix}_standard"
        print(f"copying {persona} workspace from {img} into volume {STD_VOLUME} ...", flush=True)
        r = _in_volume(f"rm -rf {dst} {dst}.tmp && cp -a /app/. {dst}.tmp && rm -rf {dst}.tmp/model_output && mv {dst}.tmp {dst} "
                       f"&& echo {iid} > /v/.stamp-{prefix} && echo en > /v/{dha.LANGUAGE_MARKER}", image=img)
        if r.returncode != 0:
            die(f"copy of {persona} workspace failed: {r.stderr[-500:]}")
        count = "find {d} -type f -print | wc -l; find {d} -type f -printf '%s\\n' | awk '{{s+=$1}} END {{printf \"%.0f\\n\", s}}'"
        a = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "bash", img, "-c",
                 count.format(d="/app -path /app/model_output -prune -o")], capture=True).stdout.split()
        b = _in_volume(count.format(d=dst)).stdout.split()
        if a != b:
            die(f"{persona} workspace copy differs from the image (files, bytes): image {a}, volume {b}")
        print(f"  {persona}: {b[0]} files, {int(b[1]) / 1e9:.2f} GB, same as the image", flush=True)


def phase_a(*, tid, run_name, cfg, meta, child_env, secret_names, quota, final_case, extra_volumes=(), extra_service_env=None):
    """One task in a fresh upstream task container. Returns the container exit code.

    The agent's work folder is /app: a fresh volume holding a copy of the persona's standard workspace,
    made with upstream's _copytree_fast command (cp -a --reflink=auto). Its logs go to /logs/agent,
    another fresh volume. Both are dropped after the case (results are copied out of <case> first)."""
    runs_root_name = f"{AGENT_NAME}--{cfg['model_name']}--{run_name}"
    gen = EVAL / ".generated" / "harbor_parity" / run_name / tid
    gen.mkdir(parents=True, exist_ok=True)
    cfg_path = gen / "run_config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")  # ${WSB_*} templates only
    # Each case gets its own empty run dir (inside the masked evaluation/output),
    # so the agent cannot see earlier cases' results.
    stage = EVAL / "output" / ".harbor-parity-stage" / run_name / tid
    shutil.rmtree(stage, ignore_errors=True)
    stage_runs_root = stage / runs_root_name
    token = f"{rib._safe_name(tid)}-{uuid.uuid4().hex[:12]}"
    view_root, evaluation_metadata = rib._prepare_agent_task_view(EVAL, dataset="full", task_id=tid, view_token=token)
    hidden_root = EVAL / ".generated" / "agent_task_views" / "_hidden" / token
    empty_root, hidden_output_root = rib._prepare_container_output_mounts(hidden_root=hidden_root, runs_root=stage_runs_root)
    name = f"workspace-bench-task-{rib._safe_name(tid)}-{uuid.uuid4().hex[:8]}"
    service_env = {"WORKSPACE_BENCH_TASK_CONTAINER_NAME": name, "WORKSPACE_BENCH_TASK_IMAGE_DIGEST": image_id(AGENT_IMAGE),
                   "WSB_AGENT_LOGS_DIR": AGENT_LOGS_DIR}  # read by agents/harbor_claude_code.py, not passed to the agent
    service_env.update(extra_service_env or {})
    work_volume, logs_volume = f"wsb-orig-app-{uuid.uuid4().hex[:12]}", f"wsb-orig-logs-{uuid.uuid4().hex[:12]}"
    standard = f"/s/{brc.ROLE_DIRS[meta['file_system']]}_standard"
    for v in (work_volume, logs_volume):
        run(["docker", "volume", "create", v], capture=True)
    t0 = time.time()
    cp_app = run(["docker", "run", "--rm", "--network", "none", "-v", f"{STD_VOLUME}:/s:ro", "-v", f"{work_volume}:/w",
                  "--entrypoint", "bash", AGENT_IMAGE, "-c", f"cp -a --reflink=auto {standard}/. /w && find /w -type f | wc -l"], capture=True)
    if cp_app.returncode != 0:
        for v in (work_volume, logs_volume):
            run(["docker", "volume", "rm", "-f", v], capture=True)
        die(f"{tid}: copying {standard} into the /app volume failed: {cp_app.stderr[-300:]}")
    app_copy = f"/app copy: {cp_app.stdout.strip()} files from {standard} (cp -a --reflink=auto) in {time.time() - t0:.1f}s"
    # The Harbor task image has upstream's office skills at /root/.claude/skills,
    # which Harbor's setup command copies from ~/.claude/skills. This service's
    # HOME is an empty tmpfs (/tmp/home), so put the same skills there first.
    entry = (
        'mkdir -p "$HOME/.claude" && cp -r /root/.claude/skills "$HOME/.claude/skills" && '
        f"exec python3 -u {C_EVAL}/src/task_container_entry.py --run-config {C_EVAL}/{cfg_path.relative_to(EVAL)} --task-id {tid}"
    )
    case_volume = f"wsb-orig-run-{uuid.uuid4().hex[:12]}"
    run(["docker", "volume", "create", case_volume], capture=True)
    volumes = [
        (view_root, C_EVAL / "tasks", "ro"),
        (empty_root, C_EVAL / "tasks_lite", "ro"),
        (empty_root, C_REPO / ".git", "ro"),
        (hidden_output_root, C_EVAL / "output", "ro"),
        (f"volume:{case_volume}", C_EVAL / "output" / runs_root_name, "rw"),
        (f"volume:{STD_VOLUME}", C_EVAL / "filesys", "ro"),
        (f"volume:{work_volume}", APP, "rw"),
        (f"volume:{logs_volume}", AGENT_LOGS_DIR, "rw"),
        *extra_volumes,
    ]
    cmd = compose_cmd(["bash", "-c", entry], name=name, service_env=service_env, secret_names=secret_names, volumes=volumes, quota=quota)
    log = gen / "phase_a.log"
    log.unlink(missing_ok=True)
    log.write_text(app_copy + "\n")
    started = time.time()
    try:
        try:
            rc = run(cmd, env=child_env, log=log).returncode
        finally:
            # Results back to the host stage dir (not the workdir), then drop the case volume.
            stage_runs_root.mkdir(parents=True, exist_ok=True)
            cp = run(["docker", "run", "--rm", "--network", "none", "-v", f"{case_volume}:/v:ro", "-v", f"{stage_runs_root.resolve()}:/h",
                      "--entrypoint", "bash", AGENT_IMAGE, "-c", "cd /v && tar --exclude='./*/workdir' -cf - . | tar -xf - -C /h"], capture=True)
            if cp.returncode != 0:
                print(f"[phase A] {tid}: copying results out of {case_volume} failed: {cp.stderr[-300:]}", flush=True)
            else:
                run(["docker", "volume", "rm", "-f", case_volume], capture=True)
            # Outputs and logs are in <case> by now (agent_runner's collection; the wrapper copies
            # /logs/agent into <case>/raw), so the per-case /app and /logs/agent volumes go.
            for v in (work_volume, logs_volume):
                run(["docker", "volume", "rm", "-f", v], capture=True)
    finally:
        rib._restore_evaluation_metadata(runs_root=stage_runs_root, task_id=tid, metadata=evaluation_metadata)
        shutil.rmtree(view_root, ignore_errors=True)
        shutil.rmtree(hidden_root, ignore_errors=True)
    src_case = stage_runs_root / rib._safe_name(tid)
    final_case.parent.mkdir(parents=True, exist_ok=True)
    if src_case.exists():
        shutil.move(str(src_case), str(final_case))
        rep = stage_runs_root / "agent_runner_report.json"
        if rep.exists():
            shutil.move(str(rep), str(final_case / "agent_runner_report.json"))
        shutil.copy(log, final_case / "phase_a.log")
    shutil.rmtree(stage, ignore_errors=True)
    print(f"[phase A] {tid}: container exit {rc} in {time.time() - started:.0f}s", flush=True)
    return rc


def harbor_task_settings(tid, dataset):
    """The Harbor task's [environment]: prebuilt image, cpus, memory_mb (adapter task.toml)."""
    import tomllib
    p = Path(dataset) / f"en-{int(tid):03d}" / "task.toml"
    if not p.is_file():
        die(f"Harbor task not found: {p} (generate the parity split first)")
    env = tomllib.loads(p.read_text()).get("environment") or {}
    image = env.get("docker_image")
    if not image or not image_id(image):
        die(f"Harbor task image {image!r} for en-{int(tid):03d} not found; build it with parity/prebuild.py")
    return image, env.get("cpus", 2), int(env.get("memory_mb", 8192))


def harbor_install_steps():
    """Harbor 0.26.0's agent install for this image, as (command, exec env) pairs.

    Taken from the RUN lines of Dockerfile.harbor-parity's agent stage, which
    test_identical_launch.py checks against Harbor's own setup()/install()
    byte for byte: mkdir /installed-agent, apt-get install procps (with
    DEBIAN_FRONTEND=noninteractive), the Claude Code 2.1.311 bootstrap install."""
    stage = DOCKERFILE_PARITY.read_text().split("FROM judge AS agent", 1)[1]
    cmds = [json.loads(line[len("RUN "):])[2] for line in stage.splitlines() if line.startswith('RUN ["bash", "-c", ')]
    if len(cmds) != 3 or "2.1.311" not in cmds[2]:
        die(f"expected 3 install RUN lines in {DOCKERFILE_PARITY} (agent stage), found {len(cmds)}")
    return [(cmds[0], {}), (cmds[1], {"DEBIAN_FRONTEND": "noninteractive"}), (cmds[2], {})]


def phase_a_harbor(*, tid, run_name, cfg, child_env, secret_names, final_case, harbor_dataset, fs_map_src):
    """Diagnostic Phase A in the Harbor task's own image, the way the GDP.pdf parity fork ran its original side.

    Like a Harbor trial: the prebuilt task image started with `sh -c "sleep infinity"` and the task.toml
    CPU and memory limits, nothing else (writable root, Docker's default capabilities, no PID limit,
    HOME=/root); Harbor's Claude Code install run with docker exec; the agent in the image's own /app with
    its logs at /logs/agent. Upstream's part, unchanged: run_isolated_benchmark's task view,
    task_container_entry.py -> agent_runner.py in its non-parallel mode with work_dir /app (cleans
    model_output, snapshots /app, builds the prompt, runs the agent, collects outputs including misplaced
    ones), and the Phase B judge. Returns the exit code of the runner exec (or of the first failing step)."""
    image, cpus, memory_mb = harbor_task_settings(tid, harbor_dataset)
    runs_root_name = f"{AGENT_NAME}--{cfg['model_name']}--{run_name}"
    gen = EVAL / ".generated" / "harbor_parity" / run_name / tid
    shutil.rmtree(gen, ignore_errors=True)
    gen.mkdir(parents=True)
    (gen / "run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")  # ${WSB_*} templates only
    shutil.copy(fs_map_src, gen / "fs_map.json")  # work_dir /app for every role, rollback a no-op (see main)
    token = f"{rib._safe_name(tid)}-{uuid.uuid4().hex[:12]}"
    view_root, evaluation_metadata = rib._prepare_agent_task_view(EVAL, dataset="full", task_id=tid, view_token=token)
    stage = EVAL / "output" / ".harbor-parity-stage" / run_name / tid
    shutil.rmtree(stage, ignore_errors=True)
    stage_runs_root = stage / runs_root_name
    stage_runs_root.mkdir(parents=True)
    name = f"wsb-orig-{rib._safe_name(tid)}-{uuid.uuid4().hex[:8]}"
    case_volume = f"wsb-orig-run-{uuid.uuid4().hex[:12]}"
    run(["docker", "volume", "create", case_volume], capture=True)
    log = gen / "phase_a.log"
    log.write_text(f"harbor-image: {image} cpus={cpus} memory={memory_mb}m\n")
    started, rc = time.time(), 1
    try:
        start = ["docker", "run", "-d", "--name", name, "--cpus", str(cpus), "--memory", f"{memory_mb}m",
                 "-v", f"{(EVAL / 'src').resolve()}:{H_EVAL}/src:ro",
                 "-v", f"{view_root.resolve()}:{H_EVAL}/tasks:ro",
                 "-v", f"{gen.resolve()}:{H_EVAL / H_GEN_REL}:ro",
                 "-v", f"{case_volume}:{H_EVAL}/output/{runs_root_name}:rw",
                 image, "sh", "-c", "sleep infinity"]
        rc = run(start, env=child_env, log=log).returncode
        if rc == 0:
            for cmd, extra in harbor_install_steps():
                env_args = [x for k, v in extra.items() for x in ("-e", f"{k}={v}")]
                for attempt in range(3):  # the steps download (apt, downloads.claude.ai); retry network blips
                    rc = run(["docker", "exec", *env_args, name, "bash", "-c", cmd], env=child_env, log=log).returncode
                    if rc == 0:
                        break
                    print(f"[phase A] {tid}: Harbor install step failed ({rc}, attempt {attempt + 1}/3): {cmd[:60]}", flush=True)
                    time.sleep(10 * (attempt + 1))
                if rc != 0:
                    break
        if rc == 0:
            env_args = ["-e", f"WSB_AGENT_LOGS_DIR={AGENT_LOGS_DIR}",
                        "-e", f"WORKSPACE_BENCH_TASK_CONTAINER_NAME={name}",
                        "-e", f"WORKSPACE_BENCH_TASK_IMAGE_DIGEST={image_id(image)}",
                        "-e", f"WORKSPACE_BENCH_TASK_CPUS={cpus}", "-e", f"WORKSPACE_BENCH_TASK_MEMORY_MB={memory_mb}",
                        "-e", "WORKSPACE_BENCH_TASK_STORAGE_QUOTA_MODE=case-directory-watchdog"]
            env_args += [x for k in secret_names for x in ("-e", k)]  # names only; values from child_env
            rc = run(["docker", "exec", *env_args, name, "python3", "-u", f"{H_EVAL}/src/task_container_entry.py",
                      "--run-config", f"{H_EVAL / H_GEN_REL}/run_config.json", "--task-id", tid],
                     env=child_env, log=log).returncode
    finally:
        run(["docker", "rm", "-f", name], capture=True)
        cp = run(["docker", "run", "--rm", "--network", "none", "-v", f"{case_volume}:/v:ro", "-v", f"{stage_runs_root.resolve()}:/h",
                  "--entrypoint", "bash", AGENT_IMAGE, "-c", "cd /v && tar -cf - . | tar -xf - -C /h"], capture=True)
        if cp.returncode != 0:
            print(f"[phase A] {tid}: copying results out of {case_volume} failed: {cp.stderr[-300:]}", flush=True)
        else:
            run(["docker", "volume", "rm", "-f", case_volume], capture=True)
        rib._restore_evaluation_metadata(runs_root=stage_runs_root, task_id=tid, metadata=evaluation_metadata)
        shutil.rmtree(view_root, ignore_errors=True)
    src_case = stage_runs_root / rib._safe_name(tid)
    final_case.parent.mkdir(parents=True, exist_ok=True)
    if src_case.exists():
        shutil.move(str(src_case), str(final_case))
        rep = stage_runs_root / "agent_runner_report.json"
        if rep.exists():
            shutil.move(str(rep), str(final_case / "agent_runner_report.json"))
        shutil.copy(log, final_case / "phase_a.log")
    shutil.rmtree(stage, ignore_errors=True)
    print(f"[phase A] {tid}: harbor-image exit {rc} in {time.time() - started:.0f}s", flush=True)
    return rc


def phase_b(*, tid, case, child_env, secret_names, judge_model):
    """Judge one case in a fresh container from the judge image. Returns the container exit code."""
    verifier = case / "verifier"
    if verifier.exists():
        n = 1
        while (case / f"verifier.prev{n}").exists():
            n += 1
        verifier.rename(case / f"verifier.prev{n}")
    verifier.mkdir(parents=True)
    out_dir = case / "output"
    out_dir.mkdir(exist_ok=True)
    name = f"wsb-parity-judge-{rib._safe_name(tid)}-{uuid.uuid4().hex[:8]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--cpus", JUDGE_CPUS, "--memory", JUDGE_MEMORY,
           "-e", f"JUDGE_MODEL={judge_model}", "-e", "JUDGE_MAX_RETRIES=3",
           # same as the adapter's task.toml [verifier.env] (harbor-adapters d93501d)
           "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1"]
    for k in secret_names:
        cmd += ["-e", k]
    cmd += ["-v", f"{(EVAL / 'tasks' / tid).resolve()}:/tests/task:ro",
            "-v", f"{out_dir.resolve()}:/logs/wsb_collected/output:ro",
            "-v", f"{(case / 'agent.json').resolve()}:/logs/wsb_collected/agent.json:ro",
            "-v", f"{verifier.resolve()}:/logs/verifier:rw",
            JUDGE_IMAGE, "python3", "-u", "/opt/wsb/judge_case.py"]
    started = time.time()
    rc = run(cmd, env=child_env, log=verifier / "phase_b.log").returncode
    (verifier / "timing.json").write_text(json.dumps({"seconds": round(time.time() - started, 1), "exit": rc}) + "\n")
    print(f"[phase B] {tid}: judge exit {rc} in {time.time() - started:.0f}s", flush=True)
    return rc


def scan_targets(runs_root, metas):
    """Everything under the run, except unchanged copies of the standard workspace.

    A failed case keeps <case>/workdir, a full copy of the persona workspace
    (0.5-18 GB). Files whose size and mtime still match the standard workspace
    are dataset content the agent did not touch, so only new or changed files
    there are scanned."""
    out = []
    for entry in sorted(runs_root.iterdir()):
        if not entry.is_dir() or not (entry / "agent.json").exists():
            out.append(entry)
            continue
        meta = metas.get(entry.name) or {}
        standard = EVAL / "filesys" / f"{brc.ROLE_DIRS.get(meta.get('file_system'), '?')}_standard"
        for sub in sorted(entry.iterdir()):
            if sub.name != "workdir":
                out.append(sub)
                continue
            for dp, _, fs in os.walk(sub):
                for f in fs:
                    p = Path(dp) / f
                    ref = standard / p.relative_to(sub)
                    try:
                        st, rs = p.stat(), ref.stat()
                        if st.st_size == rs.st_size and int(st.st_mtime) == int(rs.st_mtime):
                            continue
                    except OSError:
                        pass
                    out.append(p)
    return out


def summarize(runs_root, task_ids):
    rows = []
    for tid in task_ids:
        case = runs_root / rib._safe_name(tid)
        agent = json.loads((case / "agent.json").read_text()) if (case / "agent.json").exists() else {}
        rew = case / "verifier" / "reward.txt"
        grading = json.loads((case / "verifier" / "grading.json").read_text()) if (case / "verifier" / "grading.json").exists() else {}
        timing = json.loads((case / "verifier" / "timing.json").read_text()) if (case / "verifier" / "timing.json").exists() else {}
        rows.append({
            "task": tid, "agentStatus": agent.get("status"), "runnerStatus": agent.get("runnerStatus"),
            "agentSeconds": round((agent.get("durationMs") or 0) / 1000, 1),
            "reward": float(rew.read_text()) if rew.exists() else None,
            "passed": grading.get("passed"), "total": grading.get("total"),
            "judgeError": None if rew.exists() else "no verdict (infra error: rerun with --phase judge)",
            "judgeSeconds": timing.get("seconds"),
        })
    (runs_root / "parity_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    for r in rows:
        print(f"  {r['task']}: agent={r['agentStatus']}/{r['runnerStatus']} {r['agentSeconds']}s  "
              f"reward={r['reward']} ({r['passed']}/{r['total']}) judge {r['judgeSeconds']}s {r['judgeError'] or ''}")
    return rows


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", action="append", required=True, help="task id, e.g. 388 or en-388 (repeatable)")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--phase", default="all", choices=["all", "agent", "judge"],
                    help="judge: (re)judge cases that have no reward yet")
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--timeout-sec", type=float, default=2000.0)
    ap.add_argument("--agent-auth", default="paritykey", choices=["paritykey", "oauth"],
                    help="oauth = CLAUDE_CODE_OAUTH_TOKEN for the agent, dev tests only")
    ap.add_argument("--agent-key-file", help="parity key file (agent paritykey, judge paritykey)")
    ap.add_argument("--proxy-url-file", help="file holding the parity proxy URL")
    ap.add_argument("--agent-oauth-token-file", help="--agent-auth oauth: token file (dev only)")
    ap.add_argument("--judge", required=True, choices=["subscription", "paritykey"])
    ap.add_argument("--judge-token-file", help="--judge subscription: Claude plan token file")
    ap.add_argument("--judge-model", default="claude-sonnet-5-5")
    ap.add_argument("--tasks-source", default=str(STUDY / "full_en_root" / "tasks"),
                    help="full English task set (HF Workspace-Bench @ 3491f9e, task_clean_en)")
    ap.add_argument("--workspaces-root", default=str(STUDY / "workspaces" / "en"),
                    help="unzipped filesys_en.zip persona folders")
    ap.add_argument("--overwrite", action="store_true", help="replace existing case results (phase agent/all)")
    ap.add_argument("--agent-env", default="upstream-sandbox", choices=["upstream-sandbox", "harbor-image"],
                    help="upstream-sandbox (default): upstream's hardened task container. harbor-image: DIAGNOSTIC, "
                         "the agent in the Harbor task image as a Harbor trial runs it (the GDP.pdf fork's way)")
    ap.add_argument("--harbor-dataset", default=str(HARBOR_DATASET),
                    help="generated Harbor parity tasks (task.toml docker_image/cpus/memory_mb), harbor-image mode")
    return ap.parse_args(argv)


def main(argv=None):
    return execute(parse_args(argv))


def execute(a, *, probe=None):
    exported = [k for k in BLOCKED if os.environ.get(k)]
    if exported:
        die(f"unset these first, they would leak to the wrong side: {', '.join(exported)}")
    found = env_files()
    if found:
        die(f"Compose would load these env files; remove them: {', '.join(found)}")

    task_ids = [task_id_of(t) for t in a.task]
    do_agent, do_judge = a.phase in ("all", "agent"), a.phase in ("all", "judge")
    base_env = {k: v for k, v in os.environ.items() if k not in BLOCKED}
    secrets, scan_files, proxy = {}, [], None
    need_key = (do_agent and a.agent_auth == "paritykey") or (do_judge and a.judge == "paritykey")
    if need_key:
        if not (a.agent_key_file and a.proxy_url_file):
            die("--agent-key-file and --proxy-url-file are required (fail closed: never fall back to api.anthropic.com)")
        secrets["key"] = read_secret(a.agent_key_file, "parity key")
        proxy = Path(a.proxy_url_file).expanduser().read_text().strip()
        if not proxy.startswith("http"):
            die("proxy URL file must hold an http(s) URL")
        scan_files.append(a.agent_key_file)
    if do_agent and a.agent_auth == "oauth":
        if not a.agent_oauth_token_file:
            die("--agent-auth oauth needs --agent-oauth-token-file")
        print("WARNING: agent on an OAuth token (dev only; parity runs use the parity key)", flush=True)
        secrets["agent_oauth"] = read_secret(a.agent_oauth_token_file, "agent OAuth token")
        scan_files.append(a.agent_oauth_token_file)
    if do_judge and a.judge == "subscription":
        if not a.judge_token_file:
            die("--judge subscription needs --judge-token-file")
        secrets["judge_token"] = read_secret(a.judge_token_file, "judge token")
        scan_files.append(a.judge_token_file)

    for img in ([AGENT_IMAGE] if do_agent else []) + ([JUDGE_IMAGE] if do_judge else []):
        if not image_id(img):
            die(f"image {img} not found; build it (see evaluation/docker/Dockerfile.harbor-parity)")
    if do_judge:
        check_judge_image()

    metas = prepare_data(task_ids, a.tasks_source, a.workspaces_root)
    if do_agent and a.agent_env == "upstream-sandbox":
        ensure_standard_volume(metas)
    runs_root = EVAL / "output" / f"{AGENT_NAME}--{a.model}--{a.run_name}"
    gen_root = EVAL / ".generated" / "harbor_parity" / a.run_name
    gen_root.mkdir(parents=True, exist_ok=True)
    fs_map_rel = Path(".generated") / "harbor_parity" / a.run_name / "fs_map.json"
    fs_map = brc._fs_map(EVAL, AGENT_NAME, a.model)
    # work_dir: /app for every role (see APP). standard_work_dir: agent_runner's non-parallel mode rolls
    # work_dir back to it after the case; a path that does not exist makes that a no-op
    # (filesys_utils.filesys_rollback), since the /app volume is discarded after the case anyway.
    fs_map["work_dir"] = {role: APP for role in fs_map["work_dir"]}
    fs_map["standard_work_dir"] = {role: "no-rollback-volume-discarded" for role in fs_map["standard_work_dir"]}
    (EVAL / fs_map_rel).write_text(json.dumps(fs_map, ensure_ascii=False, indent=2) + "\n")

    rcs = {}
    if do_agent:
        res = rib.DEFAULT_RESOURCES
        agent_env = dict(base_env)
        agent_env.update({
            "WORKSPACE_BENCH_TASK_CPUS": str(res["cpus"]), "WORKSPACE_BENCH_TASK_MEMORY": f"{res['memory_mb']}m",
            "WORKSPACE_BENCH_TASK_PIDS": str(res["pids"]), "WORKSPACE_BENCH_TASK_STORAGE": f"{res['storage_mb']}m",
            "WORKSPACE_BENCH_TASK_STORAGE_MB": str(res["storage_mb"]), "WORKSPACE_BENCH_TASK_TMPFS": f"{res['storage_mb']}m",
            "WORKSPACE_BENCH_TASK_STORAGE_QUOTA_MODE": "docker-layer",
        })
        quota = rib._storage_quota_available(compose_file=COMPOSE, cwd=EVAL, env=agent_env)
        if not quota:
            agent_env["WORKSPACE_BENCH_TASK_STORAGE_QUOTA_MODE"] = "case-directory-watchdog"
        names = ["WSB_AGENT_KEY"]
        if a.agent_auth == "paritykey":
            agent_env["WSB_AGENT_KEY"], agent_env["WSB_PROXY_URL"] = secrets["key"], proxy
            names.append("WSB_PROXY_URL")
        else:
            agent_env["WSB_AGENT_KEY"] = secrets["agent_oauth"]
        for tid in task_ids:
            case = runs_root / rib._safe_name(tid)
            if case.exists():
                if not a.overwrite:
                    die(f"{case} exists; use a new --run-name or --overwrite")
                shutil.rmtree(case)
            if a.agent_env == "harbor-image":
                cfg = run_config(run_name=a.run_name, model=a.model, timeout_sec=a.timeout_sec, agent_auth=a.agent_auth,
                                 task_id=tid, fs_map_rel=H_GEN_REL / "fs_map.json", eval_root=H_EVAL)
                rcs[tid] = phase_a_harbor(tid=tid, run_name=a.run_name, cfg=cfg, child_env=agent_env, secret_names=names,
                                          final_case=case, harbor_dataset=a.harbor_dataset, fs_map_src=EVAL / fs_map_rel)
                continue
            cfg = run_config(run_name=a.run_name, model=a.model, timeout_sec=a.timeout_sec, agent_auth=a.agent_auth,
                             task_id=tid, fs_map_rel=fs_map_rel)
            kw = probe(tid) if probe else {}
            rcs[tid] = phase_a(tid=tid, run_name=a.run_name, cfg=cfg, meta=metas[tid], child_env=agent_env,
                               secret_names=names, quota=quota, final_case=case, **kw)

    if do_judge:
        judge_env = dict(base_env)
        if a.judge == "subscription":
            judge_env["CLAUDE_CODE_OAUTH_TOKEN"] = secrets["judge_token"]
            names = ["CLAUDE_CODE_OAUTH_TOKEN"]
        else:
            judge_env["ANTHROPIC_API_KEY"], judge_env["ANTHROPIC_BASE_URL"] = secrets["key"], proxy
            names = ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"]
        for tid in task_ids:
            case = runs_root / rib._safe_name(tid)
            if not (case / "agent.json").exists():
                print(f"[phase B] {tid}: no Phase A result, skipped", flush=True)
                continue
            if a.phase == "judge" and (case / "verifier" / "reward.txt").exists():
                continue
            phase_b(tid=tid, case=case, child_env=judge_env, secret_names=names, judge_model=a.judge_model)

    rows = summarize(runs_root, task_ids) if runs_root.exists() else []
    targets = scan_targets(runs_root, metas) if runs_root.exists() else []
    scan = [sys.executable, "-I", str(SCANNER), *map(str, targets), str(gen_root)]
    for s in scan_files:
        scan += ["--secret-file", str(Path(s).expanduser())]
    if proxy:
        scan += ["--url", proxy]
    src = subprocess.run(scan).returncode
    bad_agent = [t for t, rc in rcs.items() if rc != 0]
    if bad_agent:
        print(f"Phase A container errors: {', '.join(bad_agent)}")
    return 1 if src else 0


if __name__ == "__main__":
    sys.exit(main())
