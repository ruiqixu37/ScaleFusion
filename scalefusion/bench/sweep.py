"""Experiment matrix -> agent tasks: workload x cluster x system x (NT, NS, LT, LS).

  python -m scalefusion.bench.sweep e2e   --nodes 2,4,8 [--workloads all] [--queue]
  python -m scalefusion.bench.sweep intra --nodes 8 --workloads 32s-1080p,...   (Fig. 10: N_T = N_S in 4..20)
  python -m scalefusion.bench.sweep inter --nodes 8 ...                         (Fig. 11: N in 4,6,8; L_T=1; L_S=1..N)
  python -m scalefusion.bench.sweep trace --nodes 8 --systems "intra:4,4;sf;dsp" (nsys breakdown)

Each task runs one workload on one cluster size; benchmark results are
resumable, so a task that runs out of time is re-queued (exit 75) and continues
where it stopped. Systems are ordered from lowest to highest expected memory so
an OOM (which ends the launch) costs the fewest measurements. Heavy workloads
use 2 warm-up + 3 timed forwards instead of 3 + 5 to fit the 1-hour debug queues.
"""
import argparse
import os
import shlex
import subprocess
import sys

from scalefusion.workloads import PAPER

# ScaleFusion's per-step latency on the paper's cluster at 8 GPUs (Fig. 9), used to size tasks.
PAPER_SF_8 = {"8s-1080p": 3.2, "16s-1080p": 6.3, "32s-1080p": 11, "64s-1080p": 24,
              "8s-2k": 7.9, "16s-2k": 16, "8s-4k": 23, "16s-4k": 47}
E2E_SYSTEMS = "sf;intra;dsp;os-fix;dsp-vs"


def est_latency(w, P):
    return PAPER_SF_8[w] * 8 / P


def iters_for(w, P):
    return (3, 5) if est_latency(w, P) <= 10 else (2, 3)


def task_body(nodes, workloads, systems, out, extra="", budget=3300, trace=None, iters=None):
    """One launch over `workloads` (smallest first); re-queued (exit 75) until every result exists."""
    P = nodes * 4
    wls = sorted(workloads, key=lambda w: est_latency(w, P))
    lines = [f"#SF_NODES={nodes}", "sf_need $SF_FAST/cache/t5_prompt.pt", "export SF_PG_TIMEOUT=300"]
    # light and heavy workloads get different iteration counts: two launches
    for heavy in (False, True):
        group = [w for w in wls if (iters_for(w, P) == (2, 3)) == heavy]
        if not group:
            continue
        wu, it = iters or iters_for(group[0], P)
        if trace:
            cmd = (f"python -m scalefusion.bench.step --workload {','.join(group)} --systems {shlex.quote(systems)} "
                   f"--warmup 1 --iters 2 --trace {extra}").strip()
            launch = f"scripts/launch.sh {nodes} --nsys {trace}-{'heavy' if heavy else 'light'} --"
        else:
            cmd = (f"python -m scalefusion.bench.step --workload {','.join(group)} --systems {shlex.quote(systems)} "
                   f"--warmup {wu} --iters {it} --out {out} {extra}").strip()
            launch = f"scripts/launch.sh {nodes} --"
        lines += [f"timeout {budget} {launch} {cmd}", "echo \"[task] step rc=$?\""]
    if not trace:
        lines += [f"python -m scalefusion.bench.sweep check --out {out} --workload {','.join(wls)} "
                  f"--systems {shlex.quote(systems)} --P {P} || exit 75"]
    return "\n".join(lines) + "\n"


def queue(name, body, dry):
    if dry:
        print(f"===== {name}\n{body}")
        return
    root = os.environ["SF_ROOT"]
    subprocess.run([os.path.join(root, "scripts", "task.sh"), name], input=body.encode(), check=True)


def check(out, workloads, systems, P):
    import json
    import glob
    have = set()
    for fn in [out] + glob.glob(out + ".rank*"):
        if os.path.exists(fn):
            for line in open(fn):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("P") == P:
                    have.add((r.get("workload"), r["system"]))
    sep = ";" if ";" in systems else ","
    missing = [(w, s) for w in workloads.split(",") for s in systems.split(sep) if s and (w, s) not in have]
    if missing:
        print(f"[check] P={P} missing {len(missing)}: {missing[:12]}")
        return 1
    print(f"[check] P={P} complete")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["e2e", "intra", "inter", "trace", "check"])
    ap.add_argument("--nodes", default="2")
    ap.add_argument("--workloads", default="all")
    ap.add_argument("--systems", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--prio", type=int, default=50)
    ap.add_argument("--queue", action="store_true", help="write tasks to the agent inbox (else print)")
    ap.add_argument("--workload")
    ap.add_argument("--iters", default=None, help="WARMUP,ITERS override, e.g. 1,3")
    ap.add_argument("--P", type=int)
    args = ap.parse_args()
    if args.mode == "check":
        sys.exit(check(args.out, args.workload, args.systems, args.P))
    runs = os.environ["SF_RUNS"]
    wls = list(PAPER) if args.workloads == "all" else args.workloads.split(",")
    iters = tuple(int(v) for v in args.iters.split(",")) if args.iters else None
    for nodes in [int(n) for n in args.nodes.split(",")]:
        P = nodes * 4
        if args.mode == "e2e":
            systems = args.systems or E2E_SYSTEMS
            body = task_body(nodes, wls, systems, args.out or f"{runs}/results/e2e.jsonl", iters=iters)
        elif args.mode == "intra":
            # per-block and merged (one transfer per slice) variants: per-block launches grow as N^2
            systems = args.systems or ";".join(f"intra:{n},{n}{v}" for n in (4, 8, 12, 16, 20) for v in ("", ",m"))
            body = task_body(nodes, wls, systems, args.out or f"{runs}/results/sweep_intra.jsonl", extra="--no-check", iters=iters)
        elif args.mode == "inter":
            systems = args.systems or ";".join(f"sf:{n},{n},1,{ls}" for n in (4, 6, 8) for ls in range(1, n + 1))
            body = task_body(nodes, wls, systems, args.out or f"{runs}/results/sweep_inter.jsonl", extra="--no-check", iters=iters)
        else:
            systems = args.systems or "intra:4,4;sf;dsp;dsp-vs"
            tdir = f"{runs}/traces"
            os.makedirs(tdir, exist_ok=True)
            body = task_body(nodes, wls, systems, None, trace=f"{tdir}/P{P}", budget=1500)
        queue(f"{args.prio:02d}_{args.mode}_n{nodes}", body, dry=not args.queue)

if __name__ == "__main__":
    main()
