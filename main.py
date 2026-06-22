"""
main.py — Autonomous GPU-kernel-optimization loop driven by the Claude Agent SDK.

Sibling of autoresearch/main.py, but the task is SOL-ExecBench-style kernel
optimization instead of LM training. Same clean split:

    THE AGENT      only edits one task's solution.py (proposes one kernel change).
    PYTHON (here)  does everything else: git commit, run bench.py as a subprocess
                   (correctness + timing + SOL%), decide keep/revert, log results.

Objective flip vs autoresearch: maximize SOL% (speed-of-light fraction) — i.e.
make the kernel FASTER — subject to staying CORRECT. A faster-but-wrong kernel is
rejected (correctness is the anti-reward-hacking gate, enforced by bench.py).

Usage:
    conda activate autoresearch          # env with torch + triton
    python main.py --task softmax --gpu 1
    python main.py --task layernorm --experiments 30 --gpu 1
"""

import argparse
import asyncio
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    ResultMessage,
    PermissionResultAllow,
    PermissionResultDeny,
)

REPO = Path(__file__).resolve().parent
PYTHON = sys.executable
RUN_LOG = REPO / "run.log"
RESULTS_TSV = REPO / "results.tsv"


# ---------------------------------------------------------------------------
# Enforcement: the agent may ONLY edit the selected task's solution.py. No Bash.
# ---------------------------------------------------------------------------

def make_guard(editable_path: Path):
    async def guard(tool_name, tool_input, context):
        if tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            fp = tool_input.get("file_path", "")
            try:
                same = Path(fp).resolve() == editable_path.resolve()
            except (ValueError, RuntimeError):
                same = False
            if not same:
                return PermissionResultDeny(
                    message=f"Blocked: you may only edit {editable_path}. "
                            f"reference.py, bench.py and all other files are read-only.",
                )
            return PermissionResultAllow()
        return PermissionResultAllow()
    return guard


SYSTEM_APPEND_TMPL = """
You are an autonomous GPU-kernel-optimization agent. Your ONLY job is to edit
{editable} to make the `{task}` kernel FASTER while keeping it CORRECT. A separate
Python harness does everything else automatically after you edit: it commits, runs
bench.py (correctness check + CUDA-event timing + SOL%), and keeps or reverts.

The metric is sol_pct = speed-of-light % = (theoretical-min-time / your-time)*100.
HIGHER is better. A kernel whose output does not match the reference within
tolerance is REJECTED no matter how fast — correctness is non-negotiable.

YOU DO NOT and CANNOT:
- run anything, run git, run any shell command (you have no Bash tool),
- edit any file other than {editable} (reference.py / bench.py are read-only),
- decide keep/discard — the harness compares sol_pct and decides.

EACH TURN:
1. You are told the current best sol_pct and recent history.
2. Make ONE concrete optimization to {editable}: e.g. write a fused Triton kernel,
   avoid fp32 round-trips, tune block sizes / num_warps, reduce memory passes,
   use vectorized loads, online-softmax, etc. The baseline is intentionally naive.
3. Keep run(...)'s signature and output shape/dtype identical. torch and triton
   are available. Do not weaken correctness to gain speed.
4. Reply with EXACTLY ONE final line, prefixed `CHANGE:`, no commas. Example:
   CHANGE: fused single-pass Triton softmax with online max/sum (block N=1024)
""".strip()

PROPOSE_PROMPT = """
Task: {task}    Current best sol_pct: {best}
Recent experiments (most recent last):
{history}

Propose and apply ONE optimization to the kernel now. End with a single `CHANGE:` line.
""".strip()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class _Tee:
    def __init__(self, stream, fh):
        self._stream, self._fh = stream, fh

    def write(self, data):
        self._stream.write(data)
        self._fh.write(data)
        self._fh.flush()
        return len(data)

    def flush(self):
        self._stream.flush()
        self._fh.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def setup_logging(log_path: Path):
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fh.write(f"\n{'='*70}\n# main.py session started {stamp}\n{'='*70}\n")
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)
    return fh


# ---------------------------------------------------------------------------
# Git / bench / results helpers (Python only)
# ---------------------------------------------------------------------------

def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check,
                          capture_output=True, text=True).stdout.strip()


def is_git_repo():
    return subprocess.run(["git", "rev-parse", "--git-dir"], cwd=REPO,
                          capture_output=True).returncode == 0


def head_short():
    return git("rev-parse", "--short", "HEAD")


def file_changed(path: Path):
    rel = str(path.relative_to(REPO))
    return subprocess.run(["git", "diff", "--quiet", "--", rel], cwd=REPO).returncode != 0


def parse_metrics(log_path: Path):
    """Return (sol_pct, runtime_ms, correct) or (None, None, False) on crash."""
    if not log_path.exists():
        return None, None, False
    text = log_path.read_text(errors="ignore")
    sol = re.search(r"^sol_pct:\s+([\d.]+)", text, re.M)
    rt = re.search(r"^runtime_ms:\s+([\d.]+)", text, re.M)
    cor = re.search(r"^correct:\s+(True|False)", text, re.M)
    if not sol or not cor:
        return None, None, False
    return float(sol.group(1)), (float(rt.group(1)) if rt else 0.0), (cor.group(1) == "True")


async def run_bench(task_dir, gpu, run_timeout):
    """Run bench.py as a subprocess. Returns (sol_pct, runtime_ms, correct, ran_ok)."""
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"   ▶ benchmarking… (gpu={gpu if gpu is not None else 'default'})")
    with open(RUN_LOG, "wb") as f:
        proc = await asyncio.create_subprocess_exec(
            PYTHON, "bench.py", "--task", str(task_dir), cwd=str(REPO), env=env,
            stdout=f, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=run_timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            print(f"   ✗ bench exceeded {run_timeout}s — killed")
            return None, None, False, False
    sol, rt, correct = parse_metrics(RUN_LOG)
    if sol is None:
        tail = "\n".join(RUN_LOG.read_text(errors="ignore").splitlines()[-15:])
        print(f"   ✗ bench crashed (compile/runtime error). Last lines:\n{tail}")
        return None, None, False, False
    return sol, rt, correct, True


def results_path(task):
    return REPO / f"results_{task}.tsv"


def append_result(results_tsv: Path, commit, sol, rt, status, desc):
    if not results_tsv.exists():
        results_tsv.write_text("commit\tsol_pct\truntime_ms\tstatus\tdescription\n")
    sol_s = f"{sol:.2f}" if sol is not None else "0.00"
    rt_s = f"{rt:.4f}" if rt else "0.0"
    with results_tsv.open("a") as f:
        f.write(f"{commit}\t{sol_s}\t{rt_s}\t{status}\t{desc}\n")


def results_history(results_tsv: Path, n=12):
    if not results_tsv.exists():
        return "(none yet)"
    rows = results_tsv.read_text().splitlines()[1:]
    return "\n".join(rows[-n:]) if rows else "(none yet)"


def setup_task(task, tag, editable: Path, base_branch: str, results_tsv: Path):
    if not editable.exists():
        print(f"!! task '{task}' has no solution at {editable}")
        sys.exit(1)
    if not is_git_repo():
        git("init")
        git("add", "-A")
        git("commit", "-m", "init autoresearch-execbench harness")
    branch = f"execbench/{task}-{tag}"
    if git("branch", "--list", branch):
        print(f"!! branch {branch} already exists — pick a different --tag.")
        sys.exit(1)
    # Start each task from a clean base branch (e.g. master), committing any
    # pending state first so reverts are clean.
    git("add", "-A")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode != 0:
        git("commit", "-m", f"pre-run snapshot before {branch}")
    git("checkout", base_branch)
    git("checkout", "-b", branch)
    print(f"   branch {branch} @ {head_short()} ready")
    results_tsv.write_text("commit\tsol_pct\truntime_ms\tstatus\tdescription\n")


# ---------------------------------------------------------------------------
# Agent interaction
# ---------------------------------------------------------------------------

async def propose_edit(client, task, best, history):
    prompt = PROPOSE_PROMPT.format(task=task, best=(f"{best:.2f}" if best else "n/a"),
                                   history=history)
    await client.query(prompt)
    desc = None
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    print(f"   🤖 {block.text.strip()[:600]}")
                    m = re.search(r"CHANGE:\s*(.+)", block.text)
                    if m:
                        desc = m.group(1).strip().replace("\t", " ").replace(",", ";")
                elif isinstance(block, ThinkingBlock):
                    print("      …thinking…")
                elif isinstance(block, ToolUseBlock) and block.name in ("Edit", "Write"):
                    print(f"      ✏️  edit {Path(block.input.get('file_path','')).name}")
        elif isinstance(message, ResultMessage):
            break
    return desc or "edit solution.py (no description)"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

async def run_task(task, args, base_branch):
    task_dir = REPO / "tasks" / task
    editable = task_dir / "solution.py"
    results_tsv = results_path(task)

    options = ClaudeAgentOptions(
        cwd=str(REPO),
        model=args.model,
        system_prompt={"type": "preset", "preset": "claude_code",
                       "append": SYSTEM_APPEND_TMPL.format(editable=editable, task=task)},
        allowed_tools=["Read", "Edit", "Grep", "Glob"],
        can_use_tool=make_guard(editable),
        permission_mode="default",
        max_turns=args.max_turns,
        setting_sources=["project"],
    )

    print(f"\n{'#'*70}\n# TASK: {task}   (editable: {editable.relative_to(REPO)})\n{'#'*70}")
    if not args.no_setup:
        setup_task(task, args.tag, editable, base_branch, results_tsv)

    best_sol = None
    keep_commit = head_short()
    stale = 0  # consecutive experiments with no improvement (for --patience)

    async with ClaudeSDKClient(options=options) as client:
        for n in range(1, args.experiments + 1):
            print(f"\n### [{task}] EXPERIMENT {n}/{args.experiments} ###")

            if n == 1 and not args.no_setup:
                desc, commit = "baseline", keep_commit
            else:
                desc = await propose_edit(client, task, best_sol, results_history(results_tsv))
                if not file_changed(editable):
                    print("   ⚠️  agent did not modify solution.py — skipping.")
                    continue
                git("add", str(editable.relative_to(REPO)))
                git("commit", "-m", f"exp {n}: {desc}")
                commit = head_short()
                print(f"   committed {commit}: {desc}")

            sol, rt, correct, ran_ok = await run_bench(task_dir, args.gpu, args.run_timeout)

            if not ran_ok:
                status = "crash"
            elif not correct:
                status = "reject"   # fast-but-wrong: anti-reward-hacking gate
            elif best_sol is None or sol > best_sol:
                status = "keep"
            else:
                status = "discard"

            if status in ("crash", "reject", "discard") and commit != keep_commit:
                git("reset", "--hard", keep_commit)
            if status == "keep":
                best_sol, keep_commit, stale = sol, commit, 0
            elif n > 1:
                stale += 1

            append_result(results_tsv, commit, sol, rt, status, desc)
            best_s = f"{best_sol:.2f}" if best_sol else "n/a"
            sol_s = f"{sol:.2f}" if sol is not None else "CRASH"
            note = "" if correct or not ran_ok else " (INCORRECT)"
            print(f"   → {status.upper()}: sol_pct={sol_s}{note} (best={best_s})")

            if args.patience and stale >= args.patience:
                print(f"   ⏹  no improvement for {args.patience} experiments — early stop.")
                break

    print(f"\n[{task}] done. Best sol_pct: {best_sol if best_sol else 'n/a'}  ->  {results_tsv.name}")
    return task, best_sol


async def run(args):
    base_branch = git("rev-parse", "--abbrev-ref", "HEAD") if not args.no_setup else None
    print(f"Repo:        {REPO}")
    print(f"Tasks:       {', '.join(args.task)}")
    print(f"Model:       {args.model}")
    print(f"Experiments: {args.experiments}/task   GPU: {args.gpu}   "
          f"patience: {args.patience or 'off'}   run-timeout: {args.run_timeout}s")
    print(f"Base branch: {base_branch}")
    print("=" * 70)

    summary = []
    for task in args.task:
        summary.append(await run_task(task, args, base_branch))

    print("\n" + "=" * 70)
    print("ALL TASKS DONE:")
    for task, best in summary:
        print(f"  {task:16s} best sol_pct = {best if best else 'n/a'}")


def main():
    default_tag = datetime.datetime.now().strftime("%b%d-%H%M%S").lower()
    p = argparse.ArgumentParser(description="Autonomous kernel-optimization loop via Claude Agent SDK")
    p.add_argument("--task", required=True, nargs="+",
                   help="one or more task names under tasks/ (run sequentially), e.g. softmax layernorm")
    p.add_argument("--experiments", type=int, default=40, help="max experiments per task")
    p.add_argument("--patience", type=int, default=0,
                   help="early-stop a task after N experiments with no improvement (0 = off)")
    p.add_argument("--tag", default=default_tag, help="run tag -> branch execbench/<task>-<tag>")
    p.add_argument("--model", default="claude-opus-4-8", help="model id for the agent")
    p.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the benchmark (e.g. 1)")
    p.add_argument("--run-timeout", type=int, default=300,
                   help="kill a single benchmark after this many seconds (hang/compile guard)")
    p.add_argument("--max-turns", type=int, default=12, help="max agent turns per edit proposal")
    p.add_argument("--no-setup", action="store_true", help="skip setup; continue current branch")
    p.add_argument("--log-file", default=None, help="orchestrator log path (default: main_<tag>.log)")
    args = p.parse_args()

    if args.log_file != "-":
        log_path = Path(args.log_file) if args.log_file else REPO / f"main_{args.tag}.log"
        setup_logging(log_path)
        print(f"Logging this session to {log_path}")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
