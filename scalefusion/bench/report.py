"""Distill raw run outputs into results/.

  python -m scalefusion.bench.report [--runs $SF_RUNS] [--out results]

Reads $SF_RUNS/{m0/*.json, equivalence/*.json, results/*.jsonl, traces/*.json} and
writes results/RESULTS.md plus results/summary.json. Paper targets (Fig. 9, Fig. 10)
are embedded for side-by-side comparison. On Polaris 8/16/32 GPUs are 2/4/8 nodes
(4 A100s per node), so ratios, not absolute seconds, are the comparison.
"""
import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

WL = ["8s-1080p", "16s-1080p", "32s-1080p", "64s-1080p", "8s-2k", "16s-2k", "8s-4k", "16s-4k"]
# Fig. 9: ScaleFusion s/step at 8/16/32 GPUs, and other/SF ratios (None = OOM, "na" = cannot run)
FIG9 = {
    "8s-1080p": ([3.2, 1.7, 0.99], [0.97, 1.30, 1.36], [0.99, 1.06, 1.13], [1.05, 2.19, "na"]),
    "16s-1080p": ([6.3, 3.3, 1.8], [0.99, 1.34, 1.44], [0.99, 1.06, 1.11], [1.06, 2.28, "na"]),
    "32s-1080p": ([11, 5.7, 3.1], [1.06, 1.38, 1.48], [0.99, 1.08, 1.12], [1.06, 2.29, "na"]),
    "64s-1080p": ([24, 12, 6.4], [None, 1.52, 1.58], [0.99, 1.08, 1.12], [None, 2.35, "na"]),
    "8s-2k": ([7.9, 4.2, 2.3], [0.99, 1.27, 1.33], [0.99, 1.04, 1.10], [1.04, 2.01, "na"]),
    "16s-2k": ([16, 8.2, 4.3], [1.12, 1.29, 1.42], [0.99, 1.05, 1.10], [1.05, 2.05, "na"]),
    "8s-4k": ([23, 12, 6.1], [1.09, 1.20, 1.26], [0.99, 1.03, 1.08], [1.03, 1.72, "na"]),
    "16s-4k": ([47, 23, 12], [None, 1.31, 1.31], [0.94, 1.04, 1.07], [None, 1.72, "na"]),
}
# Fig. 10: intra-only, 4 slices, 32 GPUs: compute, all comm, exposed comm, total (s)
FIG10 = {"32s-1080p": (2.82, 2.25, 0.60, 3.43), "64s-1080p": (6.01, 4.92, 1.26, 7.28),
         "8s-2k": (2.03, 1.32, 0.52, 2.55), "16s-2k": (4.04, 2.56, 0.67, 4.73),
         "8s-4k": (5.67, 2.45, 0.93, 6.61), "16s-4k": (11.35, 4.97, 1.33, 12.69)}
HIDDEN_GB = {"8s-1080p": 2.256, "16s-1080p": 4.512, "32s-1080p": 9.02, "64s-1080p": 18.05,
             "8s-2k": 3.98, "16s-2k": 7.96, "8s-4k": 8.96, "16s-4k": 17.92}


def load_jsonl(path):
    rows = []
    for fn in [path] + sorted(glob.glob(path + ".rank*")):
        if os.path.exists(fn):
            for line in open(fn):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def fmt(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    return f"{v:.{nd}f}"


def latest(rows):
    """Keep the newest row per (workload, system, P, net)."""
    out = {}
    for r in rows:
        out[(r.get("workload"), r.get("system"), r.get("P"), r.get("net", ""))] = r
    return out


def pick(rows, w, s, P, jobid=None):
    """Newest row for (w, s, P), preferring the given allocation (GPU speed varies ~20% across nodes)."""
    cand = [r for r in rows if r.get("workload") == w and r.get("system") == s and r.get("P") == P]
    if jobid:
        same = [r for r in cand if r.get("jobid") == jobid]
        if same:
            return same[-1], True
    return (cand[-1], False) if cand else (None, False)


def lat_row(r):
    if not r:
        return None
    if r.get("status") == "OOM":
        return "OOM"
    if r.get("status") == "unsupported":
        return "n/a"
    return r.get("latency_s")


def lat(tab, w, s, P, net="ofi"):
    r = tab.get((w, s, P, net))
    if not r:
        return None
    if r.get("status") == "OOM":
        return "OOM"
    if r.get("status") == "unsupported":
        return "n/a"
    return r.get("latency_s")


def ratio(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b:
        return a / b
    return a if isinstance(a, str) else None


def bw_formula(w, nodes, bw_node=50e9):
    n = nodes
    if n <= 1:
        return 0.0
    return 56 * HIDDEN_GB[w] * 1e9 * (1 / n) * (1 - 1 / n) / bw_node


def section_m0(runs, md, summ):
    files = sorted(glob.glob(f"{runs}/m0/*.json"))
    if not files:
        return
    md.append("## M0: communication probe\n")
    md.append("| run | P | net | zero-size ok | wait non-blocking | best world A2A algbw GB/s | node injection GB/s | overlap wall / max(compute, comm) |")
    md.append("|---|---|---|---|---|---|---|---|")
    rows = []
    for fn in files:
        r = json.load(open(fn))
        world = [a for a in r.get("a2a", []) if a["scope"] == "world"]
        best = max(world, key=lambda a: a["algbw_GBps"]) if world else None
        ov = r.get("overlap", {})
        row = {"file": os.path.basename(fn), "P": r["info"]["world"], "net": r["info"]["net"],
               "zero_ok": r["zero_size_world"]["ok"], "nonblocking": r["host_wait"]["nonblocking"],
               "algbw": best and best["algbw_GBps"], "inj": best and best["node_injection_GBps"],
               "overlap_ratio": ov.get("overlap_ratio"), "gate": ov.get("gate_pass")}
        rows.append(row)
        md.append(f"| {row['file']} | {row['P']} | {row['net']} | {row['zero_ok']} | {row['nonblocking']} | "
                  f"{fmt(row['algbw'])} | {fmt(row['inj'])} | {fmt(row['overlap_ratio'])} ({'pass' if row['gate'] else 'FAIL'}) |")
    md.append("")
    summ["m0"] = rows


def section_equivalence(runs, md, summ):
    files = sorted(glob.glob(f"{runs}/equivalence/*.json"))
    if not files:
        return
    md.append("## Correctness gates (M1-M7)\n")
    md.append("| run | P | precision | workload | checks | failed | worst rel. L2 (gated) |")
    md.append("|---|---|---|---|---|---|---|")
    out = []
    for fn in files:
        r = json.load(open(fn))
        gated = [x for x in r["rows"] if x.get("pass") is not None and "rel_l2" in x]
        worst = max((x["rel_l2"] for x in gated), default=None)
        out.append({"file": os.path.basename(fn), "P": r["P"], "precision": r["precision"],
                    "workload": r["workload"], "n": r["n"], "failed": r["failed"], "worst": worst})
        md.append(f"| {os.path.basename(fn)} | {r['P']} | {r['precision']} | {r['workload']} | {r['n']} | "
                  f"{r['failed']} | {fmt(worst, 2) if worst is None else f'{worst:.1e}'} |")
        notes = [x for x in r["rows"] if x.get("note")]
        for x in notes:
            md.append(f"| ↳ {x['case']} | | | | | info | {x['rel_l2']:.1e} ({x['note']}) |")
    md.append("")
    summ["equivalence"] = out


def section_e2e(runs, md, summ):
    rows = load_jsonl(f"{runs}/results/e2e.jsonl")
    if not rows:
        return
    tab = latest(rows)
    Ps = sorted({r["P"] for r in rows})
    md.append("## End-to-end latency (Fig. 9)\n")
    md.append("Seconds per sampling step (B = 2), median of timed forwards; ratio = other ÷ ScaleFusion. "
              "Paper values in brackets are for the paper's 8/16/32-GPU points (1/2/4 p4d machines); "
              "Polaris has 4 GPUs per node, so 8/16/32 GPUs are 2/4/8 nodes.\n")
    md.append("Ratios use rows from the same allocation as the ScaleFusion row; `*` marks a ratio taken across "
              "allocations. The last column is the allocation and its slowest/fastest GPU GEMM throughput.\n")
    md.append("Paper ratios in brackets are from the paper's point with the same number of *machines* (1 node ↔ 1 "
              "machine, 2 ↔ 2, 4 ↔ 4): the same fraction of every all-to-all leaves the node and per-GPU network "
              "bandwidth is about equal, so communication relative to compute matches. The paper's seconds are "
              "quoted at the same *GPU* count. Ratios across allocations are not shown (GPU speed varies ~10-25%).\n")
    md.append("| workload | P | nodes | SF s [paper, same GPUs] | DSP(VideoSys) ÷ SF [paper] | DSP(block) ÷ SF | intra ÷ SF [paper] | Open-Sora ÷ SF [paper] | SF peak GiB | DSP-VS / OS peak GiB | job, GPU min/max |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    pidx = {8: 0, 16: 1, 32: 2}           # paper index by GPU count (seconds)
    midx = {1: 0, 2: 1, 4: 2}             # paper index by machine count (ratios)
    out = []
    for w in WL:
        for P in Ps:
            sfr, _ = pick(rows, w, "sf", P)
            sf = lat_row(sfr)
            if sf is None:
                continue
            jid = sfr.get("jobid")
            k = pidx.get(P)
            nodes = sfr.get("nodes") or max(1, P // 4)
            km = midx.get(nodes)
            pap = FIG9[w]
            got = {sname: pick(rows, w, sname, P, jid) for sname in ("dsp-vs", "dsp", "intra", "os-fix")}
            def val(sname):
                r, same = got[sname]
                v = lat_row(r)
                return v if (same or v in ("OOM", "n/a")) else None     # no cross-allocation ratios
            dvs, dbl, itr, osf = (val(x) for x in ("dsp-vs", "dsp", "intra", "os-fix"))
            mem = {"sf": sfr.get("peak_reserved_GiB"), "dsp-vs": (got["dsp-vs"][0] or {}).get("peak_reserved_GiB"),
                   "os-fix": (got["os-fix"][0] or {}).get("peak_reserved_GiB")}
            probe = sfr.get("gpu_probe") or {}
            row = {"workload": w, "P": P, "nodes": nodes, "sf": sf, "jobid": jid, "gpu_min_over_max": probe.get("min_over_max"),
                   "dsp_vs_ratio": ratio(dvs, sf), "dsp_block_ratio": ratio(dbl, sf),
                   "intra_ratio": ratio(itr, sf), "os_ratio": ratio(osf, sf), "mem": mem,
                   "paper_same_machines": None if km is None else {"dsp": pap[1][km], "intra": pap[2][km], "os": pap[3][km]},
                   "paper_sf_same_gpus": None if k is None else pap[0][k]}
            out.append(row)
            pr = lambda i: (f" [{fmt(pap[i][km]) if pap[i][km] is not None else 'OOM'}]" if km is not None else "")
            psf = f" [{fmt(pap[0][k])}]" if k is not None else ""
            md.append(f"| {w} | {P} | {nodes} | {fmt(sf)}{psf} | {fmt(row['dsp_vs_ratio'])}{pr(1)} | {fmt(row['dsp_block_ratio'])} | "
                      f"{fmt(row['intra_ratio'])}{pr(2)} | {fmt(row['os_ratio'])}{pr(3)} | {fmt(mem['sf'], 1)} | "
                      f"{fmt(mem['dsp-vs'], 1)} / {fmt(mem['os-fix'], 1)} | {jid} {fmt(probe.get('min_over_max'))} |")
    md.append("")
    # aggregate claims
    def mean_of(key, P):
        v = [r[key] for r in out if r["P"] == P and isinstance(r[key], (int, float))]
        return (statistics.mean(v), max(v), len(v)) if v else None
    md.append("### Aggregates (paper claims in brackets)\n")
    for P, lab, pd, pi in ((8, "2 nodes ↔ paper 2 machines", "1.32 mean, 1.52 max", None),
                           (16, "4 nodes ↔ paper 4 machines", "1.40 mean, 1.58 max", None),
                           (32, "8 nodes (beyond the paper)", None, None)):
        d = mean_of("dsp_vs_ratio", P)
        i = mean_of("intra_ratio", P)
        if d:
            md.append(f"- P={P} ({lab}): SF over DSP(VideoSys) {d[0]:.2f}× mean, {d[1]:.2f}× max over {d[2]} workloads"
                      + (f" [{pd}]" if pd else "") + (f"; inter-layer on top of intra {i[0]:.2f}× mean, {i[1]:.2f}× max [1.08 / 1.13]" if i else ""))
    # scaling vs the smallest P measured for SF
    for w in WL:
        base = [(P, lat_row(pick(rows, w, "sf", P)[0])) for P in Ps if isinstance(lat_row(pick(rows, w, "sf", P)[0]), (int, float))]
        if len(base) >= 2:
            p0, t0 = base[0]
            md.append(f"- strong scaling {w}: " + ", ".join(f"{P // p0}× GPUs → {t0 / t:.2f}×" for P, t in base[1:]))
    # weak scaling: twice the frames on twice the GPUs (paper: 97% on 2 machines, 103% on 4)
    pairs = [("8s-1080p", "16s-1080p"), ("16s-1080p", "32s-1080p"), ("32s-1080p", "64s-1080p"),
             ("8s-2k", "16s-2k"), ("8s-4k", "16s-4k")]
    weak = []
    for a, b in pairs:
        for P in Ps:
            ta, tb = lat_row(pick(rows, a, "sf", P)[0]), lat_row(pick(rows, b, "sf", 2 * P)[0])
            if isinstance(ta, (int, float)) and isinstance(tb, (int, float)):
                weak.append((a, P, b, 2 * P, ta / tb))
    if weak:
        md.append("- weak scaling (efficiency = t(L, P) / t(2L, 2P)): " + "; ".join(
            f"{a}@{p} → {b}@{q}: {100 * e:.0f}%" for a, p, b, q, e in weak) + " [paper: 97% on 2 machines, 103% on 4]")
    md.append("")
    summ["e2e"] = out
    summ["weak_scaling"] = weak


def section_sweeps(runs, md, summ):
    for name, title in (("sweep_intra", "Intra-only slice count (Fig. 10)"), ("sweep_inter", "Inter-layer sweep (Fig. 11)")):
        rows = load_jsonl(f"{runs}/results/{name}.jsonl")
        if not rows:
            continue
        tab = latest(rows)
        md.append(f"## {title}\n")
        by = defaultdict(list)
        for (w, s, P, net), r in tab.items():
            if r.get("status") == "ok":
                by[(w, P)].append((s, r["latency_s"]))
        md.append("| workload | P | best config | best s | default s | best gain over default |")
        md.append("|---|---|---|---|---|---|")
        gains = []
        for (w, P), lst in sorted(by.items()):
            default = "intra:4,4" if name == "sweep_intra" else "sf:4,4,1,3"
            d = dict(lst).get(default)
            s, b = min(lst, key=lambda x: x[1])
            g = d / b - 1 if d else None
            if g is not None:
                gains.append(g)
            md.append(f"| {w} | {P} | {s} | {fmt(b)} | {fmt(d)} | {fmt(100 * g if g is not None else None, 1)}% |")
        if gains:
            md.append(f"\nMean gain of the best configuration over the default: {100 * statistics.mean(gains):.1f}% "
                      f"[paper: {'2.7' if name == 'sweep_intra' else '0.7'}%]\n")
        summ[name] = {f"{w}|{P}": lst for (w, P), lst in by.items()}


def section_traces(runs, md, summ):
    """One row per (trace set, system). A trace set profiled on several ranks is reduced to its
    critical rank (most compute): every collective waits for it, so its exposed communication is
    what the schedule actually leaves uncovered; other ranks' "exposed" time is waiting for it."""
    import re
    files = sorted(glob.glob(f"{runs}/traces/*.json"))
    if not files:
        return
    sets = defaultdict(list)
    for fn in files:
        base = os.path.basename(fn)
        m = re.match(r"(.*)\.rank(\d+)\.json$", base)
        key, rank = (m.group(1), int(m.group(2))) if m else (base[:-5], None)
        try:
            sets[key].append((rank, json.load(open(fn))))
        except Exception:
            pass
    md.append("## Mechanism: trace breakdown (nsys)\n")
    md.append("Multi-rank trace sets report the critical rank (most compute). Exposed share = exposed ÷ all "
              "communication; the paper's formulas give about 1/N for intra-only and about 1/(N_T N_S) with lifting. "
              "Paper column: Fig. 10 (intra only, 4 slices, 32 GPUs) compute / comm / exposed / total.\n")
    md.append("| trace set | ranks | system | critical rank | total s | compute s | comm s | exposed s | exposed share | compute spread s | paper (Fig. 10) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    out = []
    for key, lst in sorted(sets.items()):
        systems = sorted({n for _, d in lst for n in (d.get("systems") or {})})
        for sysname in systems:
            rows = [(r, d["systems"][sysname]) for r, d in lst if sysname in (d.get("systems") or {})]
            r, agg = max(rows, key=lambda x: x[1].get("compute_s", 0))
            cps = [a.get("compute_s", 0) for _, a in rows]
            share = agg["exposed_comm_s"] / agg["comm_s"] if agg.get("comm_s") else None
            wl = sysname.split(":")[0]
            pap = FIG10.get(wl) if "intra:4,4" in sysname else None
            out.append({"set": key, "system": sysname, "critical_rank": r, "ranks": len(rows), **agg,
                        "exposed_share": share, "compute_spread": [min(cps), max(cps)]})
            md.append(f"| {key} | {len(rows)} | {sysname} | {r} | {fmt(agg.get('total_s'))} | {fmt(agg.get('compute_s'))} | "
                      f"{fmt(agg.get('comm_s'))} | {fmt(agg.get('exposed_comm_s'))} | {fmt(share)} | "
                      f"{fmt(min(cps))}–{fmt(max(cps))} | {'/'.join(fmt(v) for v in pap) if pap else ''} |")
    md.append("")
    summ["traces"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("SF_RUNS"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("SF_ROOT", "."), "results"))
    args = ap.parse_args()
    md = ["# ScaleFusion replication results (Polaris)\n",
          "Generated by `python -m scalefusion.bench.report` from the raw outputs under `$SF_RUNS`.\n"]
    summ = {}
    for fn in (section_m0, section_equivalence, section_e2e, section_sweeps, section_traces):
        fn(args.runs, md, summ)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "RESULTS.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
