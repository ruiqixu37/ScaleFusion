"""Compute / communication / overlap breakdown from Nsight Systems traces.

  python -m scalefusion.bench.trace REPORT.nsys-rep|REPORT.sqlite [--json out.json] [--per-iter] [--device N]

Input: a report of one rank captured between cudaProfilerStart/Stop (scripts/nsys_wrap.sh), in which
`scalefusion.bench.step --trace` wraps each timed forward in an NVTX range "fwd:<system>:<iter>".
<system> is everything between "fwd:" and the last ':' and may itself contain ':' and ',' (e.g.
"fwd:sf:4,4,1,3:0", or "fwd:8s-1080p:sf:4,4,1,3:0" with the workload in front); a leading workload
token such as "8s-1080p" is also reported on its own as `workload`, the rest as `spec`. Forwards outside
the ranges (warm-ups sharing the capture) are never counted, and every other NVTX range ("spatial3",
"temporal3", ...) is ignored. A .nsys-rep is exported
once, next to itself, by `$NSYS export --type sqlite --force-overwrite true -o X.export<pid>.sqlite
X.nsys-rep` renamed to X.sqlite, so an interrupted export never leaves a partial X.sqlite (NSYS defaults
to "nsys"; the export reruns when X.sqlite is missing or older than the report).

Per fwd range, on its window [start, end] of the CPU timeline (the benchmark synchronizes before closing
the range, so kernels launched inside it also run inside it; kernel intervals are clipped to the window
regardless), with interval unions by sort-and-sweep because kernels overlap across streams:
  compute_s       measure of the union of non-NCCL kernel intervals
  comm_s          measure of the union of NCCL kernel intervals (kernel name contains "nccl", any case)
  overlap_s       measure of the intersection of the two unions
  exposed_comm_s  comm_s - overlap_s
  idle_s          total_s - measure of the union of all kernel intervals
  identity_err_s  total_s - (compute_s + exposed_comm_s); equals idle_s. Fig. 10 has it within 0.02 s.
  n_nccl          number of NCCL kernels in the window
Diagnostics: exposed_frac = exposed / comm (expected: about 1/N intra-only, about 1/16 at the
defaults); nccl_by_name (the dist.barrier() that closes each timed forward is an AllReduce kernel, block
all-to-alls are SendRecv); memops_s / memops_idle_s (memcpy/memset time and the part of idle_s it
covers: memory operations are not kernels, so they never count as compute); clipped_s (kernel time
outside the window, expected ~0). Per system: the median over iterations of every field, plus the
largest |identity_err_s|. Only the rank's GPU is analyzed: per process, the device with the most kernel
time inside its fwd ranges (override with --device); kernels of other processes are never counted.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import urllib.parse
from collections import OrderedDict, defaultdict, namedtuple

PREFIX = "fwd:"
WORKLOAD_RE = re.compile(r"\d+s-[0-9a-z]+")  # scalefusion.workloads names: 8s-1080p, 16s-2k, 4s-720p
KERNEL_TABLE = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMOP_TABLES = ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
NAME_COLS = ("shortName", "demangledName", "mangledName")  # kernel name ids -> StringIds(id, value)
# NVTX range event types (ENUM_NSYS_EVENT_TYPE): NvtxPushPopRange, NvtxStartEndRange, NVTXT variants.
NVTX_RANGE_TYPES = (59, 60, 70, 71)
TID_BITS = 0xFFFFFF  # globalTid = globalPid | thread id in the low 24 bits (as nsys's own reports decode it)
FIG10_TOL_S = 0.02
CLIP_WARN_S = 1e-3
NS_PER_S = 1e9
TIME_FIELDS = ("total", "compute", "comm", "overlap", "exposed_comm", "idle", "identity_err",
               "memops", "memops_idle", "clipped")
MEDIAN_FIELDS = tuple(f + "_s" for f in TIME_FIELDS) + ("exposed_frac", "n_nccl", "n_kernels")

Kernel = namedtuple("Kernel", "start end nccl name device stream pid", defaults=(None, None, None, None))
MemOp = namedtuple("MemOp", "start end device pid")
Range = namedtuple("Range", "start end name gtid")


class TraceError(RuntimeError):
    """The report cannot give a breakdown: missing tables, no fwd ranges, failed export."""


# ---- interval arithmetic on integer ns ---------------------------------------------------------------

def union(intervals):
    """Sorted, disjoint union of (start, end) intervals by sort-and-sweep; empty intervals are dropped."""
    out = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def measure(disjoint):
    """Total length of a disjoint interval list, as returned by union() or intersect()."""
    return sum(e - s for s, e in disjoint)


def intersect(a, b):
    """Intersection of two sorted, disjoint interval lists (two-pointer sweep)."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip(intervals, lo, hi):
    """Intervals cut to [lo, hi]; those that do not overlap it are dropped."""
    out = []
    for s, e in intervals:
        s, e = max(s, lo), min(e, hi)
        if s < e:
            out.append((s, e))
    return out


def window_breakdown(ws, we, kernels, memops=()):
    """Breakdown of one window [ws, we], all in integer ns.

    kernels: objects with .start, .end, .nccl (and .name, .stream for the diagnostics), e.g. Kernel;
    memops: (start, end) pairs. Kernels that do not overlap the window are ignored.
    """
    comp, comm = [], []
    by_name = defaultdict(list)
    streams = {"compute": set(), "nccl": set()}
    n_kernels = n_nccl = clipped = 0
    for k in kernels:
        s, e = max(k.start, ws), min(k.end, we)
        if s >= e:
            continue
        n_kernels += 1
        clipped += (k.end - k.start) - (e - s)
        if k.nccl:
            n_nccl += 1
            comm.append((s, e))
            by_name[str(k.name)].append((s, e))
            streams["nccl"].add(k.stream)
        else:
            comp.append((s, e))
            streams["compute"].add(k.stream)
    uc, um = union(comp), union(comm)
    busy_u = union(uc + um)
    total, compute, comm_ns, busy = we - ws, measure(uc), measure(um), measure(busy_u)
    overlap = measure(intersect(uc, um))
    exposed = comm_ns - overlap
    assert busy == compute + exposed, "interval arithmetic broke inclusion-exclusion"
    mo = union(clip(memops, ws, we))
    memops_ns = measure(mo)
    return {
        "total": total, "compute": compute, "comm": comm_ns, "overlap": overlap, "exposed_comm": exposed,
        "idle": total - busy, "identity_err": total - (compute + exposed),
        "memops": memops_ns, "memops_idle": memops_ns - measure(intersect(mo, busy_u)), "clipped": clipped,
        "n_kernels": n_kernels, "n_nccl": n_nccl,
        "nccl_by_name": {n: {"count": len(v), "busy": measure(union(v))} for n, v in sorted(by_name.items())},
        "streams": {k: sorted(x for x in v if x is not None) for k, v in streams.items()},
    }


def parse_name(text):
    """'fwd:<system>:<iter>' -> (system, iter). Without a trailing integer: (everything after 'fwd:', None)."""
    rest = text[len(PREFIX):]
    system, sep, it = rest.rpartition(":")
    if sep and system:
        try:
            return system, int(it)
        except ValueError:
            pass
    return rest, None


def split_workload(system):
    """'8s-1080p:sf:4,4,1,3' -> ('8s-1080p', 'sf:4,4,1,3'); without a leading workload -> (None, system)."""
    first, sep, rest = system.partition(":")
    if sep and rest and WORKLOAD_RE.fullmatch(first):
        return first, rest
    return None, system


# ---- export and SQLite reading ------------------------------------------------------------------------

def ensure_sqlite(report, nsys=None, reexport=False):
    """Path of the SQLite export of `report`, running `nsys export` when it is missing or stale."""
    if not os.path.exists(report):
        for ext in (".nsys-rep", ".sqlite"):  # accept the -o prefix nsys was given
            if os.path.isfile(report + ext):
                report += ext
                break
    if report.endswith(".sqlite"):
        return report
    if not os.path.isfile(report):
        raise TraceError(f"{report}: no such file")
    base = report
    for ext in (".nsys-rep", ".qdrep"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break
    out = base + ".sqlite"
    if not reexport and os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(report):
        return out
    nsys = nsys or os.environ.get("NSYS") or "nsys"
    tmp = f"{base}.export{os.getpid()}.sqlite"  # renamed into place, so a failed export leaves no X.sqlite
    cmd = [nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", tmp, report]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    except OSError as e:
        raise TraceError(f"cannot run {nsys!r} (set NSYS to the nsys binary): {e}") from e
    if p.returncode != 0 or not os.path.isfile(tmp):
        if os.path.exists(tmp):
            os.remove(tmp)
        tail = "\n".join((p.stdout or "").strip().splitlines()[-15:])
        raise TraceError(f"nsys export failed (exit {p.returncode}): {' '.join(cmd)}\n{tail}")
    os.replace(tmp, out)
    return out


def _connect(path):
    if not os.path.isfile(path):
        raise TraceError(f"{path}: no such file")
    return sqlite3.connect("file:" + urllib.parse.quote(os.path.abspath(path)) + "?mode=ro", uri=True)


def _tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}


def _columns(con, table):
    return {r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}


def _opt(col, cols):
    return f'"{col}"' if col in cols else "NULL"


def _strings(con, tables, ids):
    ids = sorted(ids)
    if not ids:
        return {}
    if "StringIds" not in tables:
        raise TraceError("names are StringIds references but the export has no StringIds table")
    out = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.update(con.execute(f"SELECT id, value FROM StringIds WHERE id IN ({','.join('?' * len(chunk))})",
                               chunk))
    return out


def _range_types(con, tables):
    """NVTX range event types, from ENUM_NSYS_EVENT_TYPE when the export has it."""
    if "ENUM_NSYS_EVENT_TYPE" in tables and {"id", "name"} <= _columns(con, "ENUM_NSYS_EVENT_TYPE"):
        found = sorted(i for i, n in con.execute("SELECT id, name FROM ENUM_NSYS_EVENT_TYPE")
                       if isinstance(n, str) and n.lower().startswith("nvtx") and n.lower().endswith("range"))
        if found:
            return found
    return list(NVTX_RANGE_TYPES)


def read_ranges(con, tables, warnings):
    """NVTX ranges whose text starts with 'fwd:', sorted by start."""
    if "NVTX_EVENTS" not in tables:
        raise TraceError("no NVTX_EVENTS table: profile with -t cuda,nvtx around forwards wrapped in "
                         f"NVTX ranges '{PREFIX}<system>:<iter>'")
    cols = _columns(con, "NVTX_EVENTS")
    join = ""
    if "textId" in cols and "StringIds" in tables:  # registered strings live in StringIds
        join = "LEFT JOIN StringIds AS s ON s.id = n.textId"
        text = "coalesce(s.value, n.text)" if "text" in cols else "s.value"
    elif "text" in cols:
        text = "n.text"
    else:
        raise TraceError("NVTX_EVENTS has neither a text nor a textId column")
    where = f"{text} LIKE '{PREFIX}%'"
    if "eventType" in cols:
        where += f" AND n.eventType IN ({', '.join(str(t) for t in _range_types(con, tables))})"
    q = (f'SELECT n."start", n."end", {text}, {"n.globalTid" if "globalTid" in cols else "NULL"} '
         f'FROM NVTX_EVENTS AS n {join} WHERE {where} ORDER BY n."start"')
    out, unended, backwards = [], 0, 0
    for s, e, name, gtid in con.execute(q):
        if not isinstance(name, str) or not name.startswith(PREFIX):  # LIKE ignores case
            continue
        if e is None:
            unended += 1
        elif e < s:
            backwards += 1
        else:
            out.append(Range(s, e, name, gtid))
    if unended:
        warnings.append(f"{unended} {PREFIX} range(s) without an end (unterminated when the capture stopped) "
                        "were skipped")
    if backwards:
        warnings.append(f"{backwards} {PREFIX} range(s) ending before they start were skipped")
    return out


def window_filter(windows):
    """(lo, hi, hit): the hull of the windows and a predicate 'does [s, e) overlap one of them'."""
    w = union(windows)
    starts, ends = [a for a, _ in w], [b for _, b in w]

    def hit(s, e):
        j = bisect.bisect_left(starts, e) - 1  # the last window starting before e
        return j >= 0 and ends[j] > s

    return (starts[0], ends[-1], hit) if w else (0, 0, lambda s, e: False)


def read_kernels(con, tables, windows, warnings):
    """Kernels overlapping one of the windows, sorted by start, classified NCCL / not by any of their names.

    Rows are streamed and filtered, so warm-up forwards inside the same capture range cost no memory.
    """
    if KERNEL_TABLE not in tables:
        raise TraceError(f"no {KERNEL_TABLE} table: no CUDA kernels in the capture (profile with -t cuda)")
    cols = _columns(con, KERNEL_TABLE)
    names = [c for c in NAME_COLS if c in cols]
    if not names:
        raise TraceError(f"{KERNEL_TABLE} has none of the name columns {', '.join(NAME_COLS)}")
    q = (f'SELECT "start", "end", {_opt("deviceId", cols)}, {_opt("streamId", cols)}, '
         f'{_opt("globalPid", cols)}, {", ".join(_opt(c, cols) for c in names)} '
         f'FROM {KERNEL_TABLE} WHERE "start" < ? AND "end" > ?')
    lo, hi, hit = window_filter(windows)
    rows = [r for r in con.execute(q, (hi, lo)) if hit(r[0], r[1])]
    rows.sort(key=lambda r: r[0])
    strings = _strings(con, tables, {v for r in rows for v in r[5:] if isinstance(v, int)})
    info, out, unnamed = {}, [], 0
    for r in rows:
        key = r[5:]
        if key not in info:
            resolved = [strings.get(v) if isinstance(v, int) else v for v in key]
            resolved = [n for n in resolved if isinstance(n, str) and n]
            info[key] = (any("nccl" in n.lower() for n in resolved), resolved[0] if resolved else None)
        nccl, name = info[key]
        unnamed += name is None
        out.append(Kernel(r[0], r[1], nccl, name, r[2], r[3], r[4]))
    if unnamed:
        warnings.append(f"{unnamed} kernel(s) have no name in StringIds and count as compute")
    return out


def read_memops(con, tables, windows):
    """memcpy / memset activities overlapping one of the windows, sorted by start (absent tables: none)."""
    lo, hi, hit = window_filter(windows)
    out = []
    for t in MEMOP_TABLES:
        if t not in tables:
            continue
        cols = _columns(con, t)
        q = (f'SELECT "start", "end", {_opt("deviceId", cols)}, {_opt("globalPid", cols)} '
             f'FROM {t} WHERE "start" < ? AND "end" > ?')
        out.extend(MemOp(*r) for r in con.execute(q, (hi, lo)) if hit(r[0], r[1]))
    out.sort(key=lambda m: m.start)
    return out


def _export_meta(con, tables):
    if "META_DATA_EXPORT" not in tables:
        return {}
    try:
        return {str(k): v for k, v in con.execute(
            "SELECT name, value FROM META_DATA_EXPORT WHERE name LIKE 'EXPORT_SCHEMA_VERSION%'")}
    except sqlite3.Error:
        return {}


class _Index:
    """Activities sorted by start; overlapping(ws, we) returns those with start < we and end > ws."""

    def __init__(self, items):
        self.items = items
        self.starts = [x.start for x in items]
        self.max_len = max((x.end - x.start for x in items), default=0)

    def overlapping(self, ws, we):
        i0 = bisect.bisect_left(self.starts, ws - self.max_len)
        i1 = bisect.bisect_left(self.starts, we)
        return [x for x in self.items[i0:i1] if x.end > ws]


# ---- analysis -----------------------------------------------------------------------------------------

def _pid(gtid):
    return None if gtid is None else (gtid >> 24) & TID_BITS


def _record(r, dev, b):
    system, it = parse_name(r.name)
    workload, spec = split_workload(system)
    rec = {"name": r.name, "system": system, "workload": workload, "spec": spec, "iter": it,
           "pid": _pid(r.gtid), "device": dev, "start_ns": r.start, "end_ns": r.end}
    rec.update({f + "_s": b[f] / NS_PER_S for f in TIME_FIELDS})
    rec["exposed_frac"] = b["exposed_comm"] / b["comm"] if b["comm"] else None
    rec["n_nccl"], rec["n_kernels"] = b["n_nccl"], b["n_kernels"]
    rec["nccl_by_name"] = {n: {"count": v["count"], "busy_s": v["busy"] / NS_PER_S}
                           for n, v in b["nccl_by_name"].items()}
    rec["streams"] = b["streams"]
    return rec


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def aggregate(records):
    """Per system (per system and process when several processes have fwd ranges): medians over iterations."""
    multi = len({r["pid"] for r in records}) > 1
    groups = OrderedDict()
    for r in records:
        groups.setdefault(f"{r['system']}@pid{r['pid']}" if multi else r["system"], []).append(r)
    out = OrderedDict()
    for key, rs in groups.items():
        a = {"system": rs[0]["system"], "workload": rs[0]["workload"], "spec": rs[0]["spec"],
             "pid": rs[0]["pid"], "device": rs[0]["device"], "iters": len(rs), "iter_ids": [r["iter"] for r in rs]}
        a.update({f: _median([r[f] for r in rs]) for f in MEDIAN_FIELDS})
        a["identity_err_max_s"] = max(abs(r["identity_err_s"]) for r in rs)
        names = sorted({n for r in rs for n in r["nccl_by_name"]})
        a["nccl_by_name"] = {n: {k: _median([r["nccl_by_name"].get(n, {}).get(k, 0) for r in rs])
                                 for k in ("count", "busy_s")} for n in names}
        out[key] = a
    return out


def analyze_sqlite(path, device=None):
    """Breakdown of every fwd range in an nsys SQLite export: {"ranges", "systems", "warnings", ...}."""
    con = _connect(path)
    try:
        return _analyze(con, path, device)
    except sqlite3.DatabaseError as e:
        raise TraceError(f"{path}: {e}") from e
    finally:
        con.close()


def _analyze(con, path, device):
    warnings = []
    tables = _tables(con)
    ranges = read_ranges(con, tables, warnings)
    if not ranges:
        raise TraceError(f"{path}: no NVTX range starting with {PREFIX!r} (trace with "
                         "scalefusion.bench.step --trace under scripts/launch.sh --nsys)")
    windows = [(r.start, r.end) for r in ranges]
    kernels = _Index(read_kernels(con, tables, windows, warnings))
    memops = _Index(read_memops(con, tables, windows))
    procs = [None if r.gtid is None else r.gtid & ~TID_BITS for r in ranges]  # == kernels' globalPid

    def mine(x, proc):  # unknown on either side: cannot tell, keep
        return x.pid is None or proc is None or x.pid == proc

    cands = [[k for k in kernels.overlapping(r.start, r.end) if mine(k, p)] for r, p in zip(ranges, procs)]
    # The rank's GPU: per process, the device with the most kernel time inside that process's fwd ranges.
    per_dev = OrderedDict()
    for r, p, ks in zip(ranges, procs, cands):
        d = per_dev.setdefault(p, OrderedDict())
        for k in ks:
            d[k.device] = d.get(k.device, 0) + min(k.end, r.end) - max(k.start, r.start)
    chosen = {}
    for p, d in per_dev.items():
        dev = device if device is not None else (max(d, key=d.get) if d else None)
        chosen[p] = dev
        others = sorted(x for x in d if x != dev and x is not None)
        if others:
            who = "" if p is None else f"pid {_pid(p)}: "
            warnings.append(f"{who}kernels on device(s) {others} inside {PREFIX} ranges were ignored; "
                            f"analyzed device {dev} (choose with --device)")
    records = []
    for r, p, ks in zip(ranges, procs, cands):
        dev = chosen[p]
        ks = [k for k in ks if dev is None or k.device == dev]
        ms = [(m.start, m.end) for m in memops.overlapping(r.start, r.end)
              if mine(m, p) and (dev is None or m.device == dev)]
        records.append(_record(r, dev, window_breakdown(r.start, r.end, ks, ms)))
    worst = max(rec["clipped_s"] for rec in records)
    if worst > CLIP_WARN_S:
        n = sum(rec["clipped_s"] > CLIP_WARN_S for rec in records)
        warnings.append(f"{n} {PREFIX} range(s) have kernels running past the range boundary (up to "
                        f"{worst:.4f} s clipped): the benchmark should synchronize before closing each range")
    seen = defaultdict(int)
    for rec in records:
        seen[(rec["pid"], rec["name"])] += 1
    dups = sorted({name for (_, name), c in seen.items() if c > 1})
    if dups:
        warnings.append(f"{len(dups)} {PREFIX} range name(s) occur more than once in one process, e.g. "
                        f"{dups[0]!r}: their iterations are aggregated together")
    npid = len({rec["pid"] for rec in records})
    if npid > 1:
        warnings.append(f"{PREFIX} ranges come from {npid} processes; systems are keyed '<system>@pid<pid>'")
    return {"sqlite": path, "export_schema": _export_meta(con, tables), "ranges": records,
            "systems": aggregate(records), "warnings": warnings}


def analyze(report, device=None, nsys=None, reexport=False):
    """ensure_sqlite() then analyze_sqlite(); the result also names the input report."""
    res = analyze_sqlite(ensure_sqlite(report, nsys=nsys, reexport=reexport), device=device)
    return {"report": report, **res}


# ---- output -------------------------------------------------------------------------------------------

_COLS = (("total", "total_s"), ("compute", "compute_s"), ("comm", "comm_s"), ("overlap", "overlap_s"),
         ("exposed", "exposed_comm_s"), ("idle", "idle_s"), ("id_err", "identity_err_s"))


def _f(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def _n(v):
    return "-" if v is None else (str(int(v)) if float(v).is_integer() else f"{v:.1f}")


def format_table(rows, tol=FIG10_TOL_S):
    """rows: {label: per-system aggregate or per-range record}. Seconds, 4 decimals."""
    head = ["system", "n"] + [c for c, _ in _COLS] + ["max|err|", "exp/comm", "nccl", "identity"]
    body = []
    for label, a in rows.items():
        err = a["identity_err_max_s"] if "identity_err_max_s" in a else abs(a["identity_err_s"])
        body.append([label, str(a.get("iters", 1))] + [_f(a[k]) for _, k in _COLS]
                    + [_f(err), _f(a["exposed_frac"], 3), _n(a["n_nccl"]), "ok" if err <= tol else "FAIL"])
    w = [max(len(row[i]) for row in [head] + body) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(row))
                     for row in [head] + body)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m scalefusion.bench.trace", description=__doc__.split("\n")[0])
    ap.add_argument("report", help="REPORT.nsys-rep (exported to REPORT.sqlite when needed) or REPORT.sqlite")
    ap.add_argument("--json", metavar="OUT", help="write per-range records and per-system medians")
    ap.add_argument("--device", type=int, default=None,
                    help="deviceId to analyze (default: the busiest device inside the fwd ranges)")
    ap.add_argument("--per-iter", action="store_true", help="also print one row per fwd range")
    ap.add_argument("--tol", type=float, default=FIG10_TOL_S, help="identity tolerance, s (Fig. 10: 0.02)")
    ap.add_argument("--reexport", action="store_true", help="rerun nsys export even if the .sqlite is fresh")
    args = ap.parse_args(argv)
    try:
        res = analyze(args.report, device=args.device, reexport=args.reexport)
    except TraceError as e:
        print(f"[trace] error: {e}", file=sys.stderr)
        return 2
    devs = sorted({str(r["device"]) for r in res["ranges"]})
    print(f"[trace] {res['sqlite']}: {len(res['ranges'])} {PREFIX} ranges, {len(res['systems'])} system(s), "
          f"device {','.join(devs)}")
    if args.per_iter:
        print(format_table(OrderedDict((r["name"], r) for r in res["ranges"]), args.tol))
        print()
    print(format_table(res["systems"], args.tol))
    print(f"seconds, median over iterations. compute / comm: time any non-NCCL / NCCL kernel runs; "
          f"exposed = comm - overlap; id_err = total - (compute + exposed) = GPU idle; "
          f"identity ok when max|id_err| <= {args.tol:g} s (Fig. 10)")
    sys.stdout.flush()  # keep the warnings after the table when both streams go to one file
    for w in res["warnings"]:
        print(f"[trace] warning: {w}", file=sys.stderr)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
        print(f"[trace] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
