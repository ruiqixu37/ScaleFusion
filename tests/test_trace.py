"""scalefusion.bench.trace on synthetic Nsight Systems SQLite exports (pure python + sqlite3; no torch, no GPU).

  cd /home/flamaj/ScaleFusion && source scripts/env.sh && nice -n 19 python -m pytest -q tests/test_trace.py

The fixture uses the nsys 2025.5 column lists of StringIds, CUPTI_ACTIVITY_KIND_KERNEL, NVTX_EVENTS and
CUPTI_ACTIVITY_KIND_MEMCPY / MEMSET (NOT NULL kept only on the columns it fills). One rank, pid 1234,
device 0. Timeline in ms; every expected number is computed by hand from it:

  A  fwd:sf:4,4,1,3:0  [100, 200]  push/pop (59); a nested "spatial0" [100, 150] range is ignored
       compute  s7 gemm [100, 130]   s9 elementwise [120, 150] (overlaps both s7 kernels)   s7 flash [140, 170]
                s7 gemm [195, 210]   runs past the range end: clipped to [195, 200]
       nccl     s13 SendRecv [110, 125 + 7 ns]   fully under compute
                s13 SendRecv [165, 185]          [165, 170] under compute
                s21 NCCL_AllGather_Test [180, 190]   upper case; overlaps the SendRecv on another stream
       memcpy   [190, 195]   in the only idle gap
       -> compute 75, comm 40 + 7 ns, overlap 20 + 7 ns, exposed 20, idle 5, 3 NCCL kernels
  between ranges: AllReduce [250, 260]; gemm [300, 320] inside the non-fwd range "warmup" [290, 330];
                  a mark "fwd:mark" at 305; a range "FWD:sf:4,4,1,3:0" (wrong case) over A
  B  fwd:sf:4,4,1,3:1  [400, 450]
       compute  s7 gemm [400, 420]   s9 flash [410, 440];   nccl  s13 SendRecv [405, 415]
       ignored: gemm and memcpy on device 1; a SendRecv of another process (pid 999) [420, 450]
       -> compute 40, comm 10, overlap 10, exposed 0, idle 10, 1 NCCL kernel
  C  fwd:intra:4,4:0  [500, 600]   registered string (textId -> StringIds)
       compute  s7 elementwise [500, 550];   nccl  s13 SendRecv [540, 600];   memset [580, 590]
       -> compute 50, comm 60, overlap 10, exposed 50, idle 0, 1 NCCL kernel
  D  fwd:sf:4,4,1,3:2  [700, 720]   start/end range (60)
       compute  s7 gemm [700, 720]  -> compute 20, nothing else
  fwd:sf:4,4,1,3:3 pushed at 800 and never popped: skipped with a warning
"""
import json
import os
import random
import sqlite3
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from scalefusion.bench import trace  # noqa: E402

MS = 1_000_000                  # ns
PID = (1 << 48) | (1234 << 24)  # serialized globalPid: a hardware-id bit, pid 1234
TID = PID | 4321                # globalTid of the thread that pushes the ranges
OTHER = 999 << 24               # globalPid of another process

NAMES = {  # kind: (shortName, demangledName)
    "gemm": ("ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn",
             "ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn"),
    "elementwise": ("elementwise_kernel", "void at::native::elementwise_kernel<128, 2, "
                    "at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::BFloat16> > >(int, T3)"),
    "flash": ("flash_fwd_kernel", "void flash_fwd_kernel<Flash_fwd_kernel_traits<72, 128, 64, 4, false, false, "
              "cutlass::bfloat16_t> >(Flash_fwd_params)"),
    "sendrecv": ("ncclDevKernel_SendRecv", "ncclDevKernel_SendRecv(ncclDevComm *, unsigned long, ncclWork *)"),
    "allreduce": ("ncclDevKernel_AllReduce_Sum_f32_RING_LL",
                  "ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevComm *, unsigned long, ncclWork *)"),
    "allgather_caps": ("NCCL_AllGather_Test", "NCCL_AllGather_Test(void)"),  # the match ignores case
}

KERNELS = [  # start, end, deviceId, streamId, globalPid, kind
    (100 * MS, 130 * MS, 0, 7, PID, "gemm"),  # A
    (120 * MS, 150 * MS, 0, 9, PID, "elementwise"),
    (140 * MS, 170 * MS, 0, 7, PID, "flash"),
    (195 * MS, 210 * MS, 0, 7, PID, "gemm"),
    (110 * MS, 125 * MS + 7, 0, 13, PID, "sendrecv"),
    (165 * MS, 185 * MS, 0, 13, PID, "sendrecv"),
    (180 * MS, 190 * MS, 0, 21, PID, "allgather_caps"),
    (250 * MS, 260 * MS, 0, 13, PID, "allreduce"),  # outside every fwd range
    (300 * MS, 320 * MS, 0, 7, PID, "gemm"),
    (400 * MS, 420 * MS, 0, 7, PID, "gemm"),  # B
    (410 * MS, 440 * MS, 0, 9, PID, "flash"),
    (405 * MS, 415 * MS, 0, 13, PID, "sendrecv"),
    (400 * MS, 450 * MS, 1, 7, PID, "gemm"),  # another GPU
    (420 * MS, 450 * MS, 0, 13, OTHER, "sendrecv"),  # another process
    (500 * MS, 550 * MS, 0, 7, PID, "elementwise"),  # C
    (540 * MS, 600 * MS, 0, 13, PID, "sendrecv"),
    (700 * MS, 720 * MS, 0, 7, PID, "gemm"),  # D
]

NVTX = [  # start, end, eventType, message, registered (textId instead of text), globalTid
    (100 * MS, 200 * MS, 59, "fwd:sf:4,4,1,3:0", False, TID),
    (100 * MS, 150 * MS, 59, "spatial0", False, TID),
    (100 * MS, 200 * MS, 59, "FWD:sf:4,4,1,3:0", False, TID),
    (290 * MS, 330 * MS, 59, "warmup", False, TID),
    (305 * MS, None, 34, "fwd:mark", False, TID),
    (400 * MS, 450 * MS, 59, "fwd:sf:4,4,1,3:1", False, TID),
    (500 * MS, 600 * MS, 59, "fwd:intra:4,4:0", True, TID),
    (700 * MS, 720 * MS, 60, "fwd:sf:4,4,1,3:2", False, TID),
    (800 * MS, None, 59, "fwd:sf:4,4,1,3:3", False, TID),
]

MEMOPS = [  # table, start, end, deviceId, globalPid
    ("CUPTI_ACTIVITY_KIND_MEMCPY", 190 * MS, 195 * MS, 0, PID),
    ("CUPTI_ACTIVITY_KIND_MEMCPY", 430 * MS, 440 * MS, 1, PID),
    ("CUPTI_ACTIVITY_KIND_MEMSET", 580 * MS, 590 * MS, 0, PID),
]

EXPECT = {  # integer ns per fwd range
    "fwd:sf:4,4,1,3:0": dict(total=100 * MS, compute=75 * MS, comm=40 * MS + 7, overlap=20 * MS + 7,
                             exposed_comm=20 * MS, idle=5 * MS, identity_err=5 * MS, memops=5 * MS,
                             memops_idle=5 * MS, clipped=10 * MS, n_nccl=3, n_kernels=7),
    "fwd:sf:4,4,1,3:1": dict(total=50 * MS, compute=40 * MS, comm=10 * MS, overlap=10 * MS, exposed_comm=0,
                             idle=10 * MS, identity_err=10 * MS, memops=0, memops_idle=0, clipped=0,
                             n_nccl=1, n_kernels=3),
    "fwd:intra:4,4:0": dict(total=100 * MS, compute=50 * MS, comm=60 * MS, overlap=10 * MS,
                            exposed_comm=50 * MS, idle=0, identity_err=0, memops=10 * MS, memops_idle=0,
                            clipped=0, n_nccl=1, n_kernels=2),
    "fwd:sf:4,4,1,3:2": dict(total=20 * MS, compute=20 * MS, comm=0, overlap=0, exposed_comm=0, idle=0,
                             identity_err=0, memops=0, memops_idle=0, clipped=0, n_nccl=0, n_kernels=1),
}
TIMES = ("total", "compute", "comm", "overlap", "exposed_comm", "idle", "identity_err", "memops",
         "memops_idle", "clipped")

DDL_FULL = """
CREATE TABLE StringIds (id INTEGER NOT NULL PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE META_DATA_EXPORT (name TEXT NOT NULL, value TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
    start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER NOT NULL, contextId INTEGER NOT NULL,
    greenContextId INTEGER, streamId INTEGER NOT NULL, correlationId INTEGER, globalPid INTEGER,
    demangledName INTEGER NOT NULL, shortName INTEGER NOT NULL, mangledName INTEGER, launchType INTEGER,
    cacheConfig INTEGER, registersPerThread INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER,
    blockX INTEGER, blockY INTEGER, blockZ INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER,
    localMemoryPerThread INTEGER, localMemoryTotal INTEGER, gridId INTEGER, sharedMemoryExecuted INTEGER,
    graphNodeId INTEGER, sharedMemoryLimitConfig INTEGER);
CREATE TABLE NVTX_EVENTS (
    start INTEGER NOT NULL, end INTEGER, eventType INTEGER NOT NULL, rangeId INTEGER, category INTEGER,
    color INTEGER, text TEXT, globalTid INTEGER, endGlobalTid INTEGER, textId INTEGER, domainId INTEGER,
    uint64Value INTEGER, int64Value INTEGER, doubleValue REAL, uint32Value INTEGER, int32Value INTEGER,
    floatValue REAL, jsonTextId INTEGER, jsonText TEXT, binaryData TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
    start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER NOT NULL, contextId INTEGER NOT NULL,
    greenContextId INTEGER, streamId INTEGER NOT NULL, correlationId INTEGER, globalPid INTEGER,
    bytes INTEGER NOT NULL, copyKind INTEGER NOT NULL, deprecatedSrcId INTEGER, srcKind INTEGER,
    dstKind INTEGER, srcDeviceId INTEGER, srcContextId INTEGER, dstDeviceId INTEGER, dstContextId INTEGER,
    migrationCause INTEGER, graphNodeId INTEGER, virtualAddress INTEGER, copyCount INTEGER);
CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
    start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER NOT NULL, contextId INTEGER NOT NULL,
    greenContextId INTEGER, streamId INTEGER NOT NULL, correlationId INTEGER, globalPid INTEGER,
    value INTEGER NOT NULL, bytes INTEGER NOT NULL, graphNodeId INTEGER, memKind INTEGER);
"""

# An older / leaner export: kernel names only as demangledName, no process ids, NVTX text only as
# registered strings, the event-type enum present, empty tables (memcpy, memset) not created.
DDL_MINIMAL = """
CREATE TABLE StringIds (id INTEGER NOT NULL PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE ENUM_NSYS_EVENT_TYPE (id INTEGER NOT NULL PRIMARY KEY, name TEXT, label TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
    start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER NOT NULL, contextId INTEGER NOT NULL,
    streamId INTEGER NOT NULL, correlationId INTEGER, demangledName INTEGER NOT NULL);
CREATE TABLE NVTX_EVENTS (
    start INTEGER NOT NULL, end INTEGER, eventType INTEGER NOT NULL, rangeId INTEGER, category INTEGER,
    color INTEGER, textId INTEGER);
"""


def write_db(path, kernels=KERNELS, nvtx=NVTX, memops=MEMOPS, schema="full", kernel_table=True):
    con = sqlite3.connect(str(path))
    con.executescript(DDL_FULL if schema == "full" else DDL_MINIMAL)
    if not kernel_table:
        con.execute("DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL")
    ids = {}

    def sid(s):
        if s not in ids:
            ids[s] = 100 + len(ids)
            con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (ids[s], s))
        return ids[s]

    for n, (s, e, dev, stream, gpid, kind) in enumerate(kernels if kernel_table else []):
        short, demangled = NAMES[kind]
        if schema == "full":
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, contextId, streamId, "
                        "correlationId, globalPid, demangledName, shortName) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?)",
                        (s, e, dev, stream, n + 1, gpid, sid(demangled), sid(short)))
        else:
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, contextId, streamId, "
                        "correlationId, demangledName) VALUES (?, ?, ?, 1, ?, ?, ?)",
                        (s, e, dev, stream, n + 1, sid(demangled)))
    for s, e, etype, msg, registered, gtid in nvtx:
        if schema == "full":
            text, text_id = (None, sid(msg)) if registered else (msg, None)
            con.execute("INSERT INTO NVTX_EVENTS (start, end, eventType, text, globalTid, textId) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (s, e, etype, text, gtid, text_id))
        else:
            con.execute("INSERT INTO NVTX_EVENTS (start, end, eventType, textId) VALUES (?, ?, ?, ?)",
                        (s, e, etype, sid(msg)))
    if schema == "full":
        for table, s, e, dev, gpid in memops:
            if table.endswith("MEMCPY"):
                con.execute(f"INSERT INTO {table} (start, end, deviceId, contextId, streamId, globalPid, bytes, "
                            "copyKind) VALUES (?, ?, ?, 1, 7, ?, 4096, 8)", (s, e, dev, gpid))
            else:
                con.execute(f"INSERT INTO {table} (start, end, deviceId, contextId, streamId, globalPid, value, "
                            "bytes) VALUES (?, ?, ?, 1, 7, ?, 0, 4096)", (s, e, dev, gpid))
        con.executemany("INSERT INTO META_DATA_EXPORT (name, value) VALUES (?, ?)",
                        [("EXPORT_SCHEMA_VERSION_MAJOR", "3"), ("EXPORT_SCHEMA_VERSION_MINOR", "23")])
    else:
        con.executemany("INSERT INTO ENUM_NSYS_EVENT_TYPE (id, name, label) VALUES (?, ?, ?)",
                        [(33, "NvtxCategory", "NVTX Category"), (34, "NvtxMark", "NVTX Mark"),
                         (59, "NvtxPushPopRange", "NVTX PushPop Range"),
                         (60, "NvtxStartEndRange", "NVTX StartEnd Range"),
                         (75, "NvtxDomainCreate", "NVTX Domain Create")])
    con.commit()
    con.close()
    return str(path)


def ns(rec, field):
    """A *_s field back in integer ns (exact: every value here is far below 2**53 ns)."""
    return round(rec[field + "_s"] * 1e9)


def check_ranges(res, memops=True):
    by = {r["name"]: r for r in res["ranges"]}
    assert list(by) == ["fwd:sf:4,4,1,3:0", "fwd:sf:4,4,1,3:1", "fwd:intra:4,4:0", "fwd:sf:4,4,1,3:2"]
    for name, exp in EXPECT.items():
        rec = by[name]
        for f in TIMES:
            want = exp[f] if memops or not f.startswith("memops") else 0
            assert ns(rec, f) == want, (name, f)
        assert rec["n_nccl"] == exp["n_nccl"] and rec["n_kernels"] == exp["n_kernels"], name
        assert rec["identity_err_s"] == rec["idle_s"]
        assert rec["device"] == 0
        assert rec["start_ns"] + exp["total"] == rec["end_ns"]
    assert by["fwd:sf:4,4,1,3:0"]["exposed_frac"] == pytest.approx(20 * MS / (40 * MS + 7), rel=1e-12)
    assert by["fwd:sf:4,4,1,3:1"]["exposed_frac"] == 0.0
    assert by["fwd:intra:4,4:0"]["exposed_frac"] == pytest.approx(50 / 60, rel=1e-12)
    assert by["fwd:sf:4,4,1,3:2"]["exposed_frac"] is None
    assert [(r["system"], r["iter"]) for r in res["ranges"]] == [
        ("sf:4,4,1,3", 0), ("sf:4,4,1,3", 1), ("intra:4,4", 0), ("sf:4,4,1,3", 2)]
    return by


def check_systems(res):
    sf, intra = res["systems"]["sf:4,4,1,3"], res["systems"]["intra:4,4"]
    assert list(res["systems"]) == ["sf:4,4,1,3", "intra:4,4"]
    assert sf["iters"] == 3 and sf["iter_ids"] == [0, 1, 2] and intra["iters"] == 1
    # medians of (A, B, D): total (100, 50, 20), compute (75, 40, 20), comm (40 + 7 ns, 10, 0), ...
    want = dict(total=50 * MS, compute=40 * MS, comm=10 * MS, overlap=10 * MS, exposed_comm=0, idle=5 * MS,
                identity_err=5 * MS, memops=0, memops_idle=0, clipped=0)
    for f, v in want.items():
        assert ns(sf, f) == v, f
    assert ns(sf, "identity_err_max") == 10 * MS
    assert sf["n_nccl"] == 1 and sf["n_kernels"] == 3
    assert sf["exposed_frac"] == pytest.approx(10 * MS / (40 * MS + 7), rel=1e-12)  # median of (A, B); D has none
    for f in TIMES:
        assert ns(intra, f) == EXPECT["fwd:intra:4,4:0"][f], f
    assert ns(intra, "identity_err_max") == 0 and intra["n_nccl"] == 1


def test_interval_primitives():
    u = trace.union([(5, 9), (0, 3), (2, 4), (9, 10), (12, 12), (11, 15), (13, 14)])
    assert u == [(0, 4), (5, 10), (11, 15)]  # overlapping, touching, empty and nested intervals
    assert trace.measure(u) == 13
    assert trace.intersect(u, [(3, 6), (9, 12), (14, 20)]) == [(3, 4), (5, 6), (9, 10), (11, 12), (14, 15)]
    assert trace.intersect(u, []) == [] and trace.union([]) == []
    assert trace.clip([(0, 5), (8, 20), (30, 40)], 3, 10) == [(3, 5), (8, 10)]
    lo, hi, hit = trace.window_filter([(10, 20), (30, 40), (15, 25)])
    assert (lo, hi) == (10, 40)
    assert hit(0, 11) and hit(24, 31) and hit(39, 50) and hit(12, 13)
    assert not hit(25, 30) and not hit(0, 10) and not hit(40, 50)
    assert not trace.window_filter([])[2](0, 1)


def test_window_breakdown_exact():
    K = trace.Kernel
    ks = [K(0, 10, False, "gemm", stream=1), K(5, 15, False, "flash", stream=2),  # two compute streams
          K(12, 30, True, "nccl_a", stream=3), K(28, 40, True, "nccl_b", stream=4),  # overlapping NCCL
          K(60, 70, False, "outside", stream=1)]
    b = trace.window_breakdown(0, 50, ks, memops=[(41, 45), (49, 55)])
    assert {k: b[k] for k in TIMES} == dict(total=50, compute=15, comm=28, overlap=3, exposed_comm=25, idle=10,
                                            identity_err=10, memops=5, memops_idle=5, clipped=0)
    assert b["n_kernels"] == 4 and b["n_nccl"] == 2
    assert b["nccl_by_name"] == {"nccl_a": {"count": 1, "busy": 18}, "nccl_b": {"count": 1, "busy": 12}}
    assert b["streams"] == {"compute": [1, 2], "nccl": [3, 4]}
    empty = trace.window_breakdown(0, 50, [])
    assert empty["idle"] == empty["identity_err"] == 50 and empty["comm"] == 0


def test_breakdown_matches_brute_force():
    """Random kernels (touching, nested, empty, outside the window) against per-ns cell counting."""
    rng = random.Random(7)
    for _ in range(300):
        ws = rng.randrange(0, 50)
        we = ws + rng.randrange(0, 120)
        ks = []
        for _ in range(rng.randrange(0, 12)):
            s = rng.randrange(-20, 160)
            ks.append(trace.Kernel(s, s + rng.randrange(0, 40), rng.random() < 0.4, "k"))
        b = trace.window_breakdown(ws, we, ks)

        def cells(nccl):
            return {t for k in ks if k.nccl == nccl for t in range(max(k.start, ws), min(k.end, we))}

        C, M = cells(False), cells(True)
        assert (b["compute"], b["comm"], b["overlap"], b["exposed_comm"], b["idle"]) == (
            len(C), len(M), len(C & M), len(M - C), (we - ws) - len(C | M))
        assert b["identity_err"] == b["idle"]
        assert b["n_nccl"] == sum(k.nccl and min(k.end, we) > max(k.start, ws) for k in ks)


def test_parse_name():
    assert trace.parse_name("fwd:sf:4,4,1,3:0") == ("sf:4,4,1,3", 0)
    assert trace.parse_name("fwd:intra:8,8,m:12") == ("intra:8,8,m", 12)
    assert trace.parse_name("fwd:dsp-vs:3") == ("dsp-vs", 3)
    assert trace.parse_name("fwd:sf:4,4") == ("sf:4,4", None)
    assert trace.parse_name("fwd:odd") == ("odd", None)
    assert trace.parse_name("fwd:8s-1080p:sf:4,4,1,3:0") == ("8s-1080p:sf:4,4,1,3", 0)
    assert trace.split_workload("8s-1080p:sf:4,4,1,3") == ("8s-1080p", "sf:4,4,1,3")
    assert trace.split_workload("16s-2k:dsp") == ("16s-2k", "dsp")
    assert trace.split_workload("sf:4,4,1,3") == (None, "sf:4,4,1,3")
    assert trace.split_workload("dsp-vs") == (None, "dsp-vs")


def test_workloads_in_one_capture(tmp_path):
    """step.py's tags put the workload first; warm-ups between the ranges share the capture range."""
    nvtx = [(100 * MS, 150 * MS, 59, "fwd:8s-1080p:sf:4,4,1,3:0", False, TID),
            (300 * MS, 340 * MS, 59, "fwd:16s-2k:sf:4,4,1,3:0", False, TID),
            (400 * MS, 420 * MS, 59, "fwd:16s-2k:sf:4,4,1,3:0", False, TID)]  # same name twice
    kernels = [(100 * MS, 140 * MS, 0, 7, PID, "gemm"), (120 * MS, 150 * MS, 0, 13, PID, "sendrecv"),
               (160 * MS, 290 * MS, 0, 7, PID, "gemm"), (200 * MS, 280 * MS, 0, 13, PID, "sendrecv"),  # warm-up
               (300 * MS, 330 * MS, 0, 7, PID, "gemm"), (400 * MS, 420 * MS, 0, 13, PID, "sendrecv")]
    res = trace.analyze(write_db(tmp_path / "wl.sqlite", kernels=kernels, nvtx=nvtx, memops=[]))
    assert list(res["systems"]) == ["8s-1080p:sf:4,4,1,3", "16s-2k:sf:4,4,1,3"]
    a, b = res["systems"]["8s-1080p:sf:4,4,1,3"], res["systems"]["16s-2k:sf:4,4,1,3"]
    assert (a["workload"], a["spec"], b["workload"], b["spec"]) == ("8s-1080p", "sf:4,4,1,3", "16s-2k", "sf:4,4,1,3")
    assert (ns(a, "compute"), ns(a, "comm"), ns(a, "overlap"), ns(a, "exposed_comm"), ns(a, "idle"),
            a["n_kernels"]) == (40 * MS, 30 * MS, 20 * MS, 10 * MS, 0, 2)
    # (300-340: gemm 30 ms, idle 10) and (400-420: SendRecv 20 ms): medians of two
    assert (b["iters"], ns(b, "total"), ns(b, "compute"), ns(b, "comm"), ns(b, "idle")) == (
        2, 30 * MS, 15 * MS, 10 * MS, 5 * MS)
    assert res["warnings"] == ["1 fwd: range name(s) occur more than once in one process, e.g. "
                               "'fwd:16s-2k:sf:4,4,1,3:0': their iterations are aggregated together"]


def test_synthetic_report_exact(tmp_path):
    res = trace.analyze(write_db(tmp_path / "rank0.sqlite"))
    by = check_ranges(res)
    check_systems(res)
    a = by["fwd:sf:4,4,1,3:0"]
    assert a["pid"] == 1234
    assert a["streams"] == {"compute": [7, 9], "nccl": [13, 21]}
    assert {n: (v["count"], round(v["busy_s"] * 1e9)) for n, v in a["nccl_by_name"].items()} == {
        "NCCL_AllGather_Test": (1, 10 * MS), "ncclDevKernel_SendRecv": (2, 35 * MS + 7)}
    agg = res["systems"]["sf:4,4,1,3"]["nccl_by_name"]["ncclDevKernel_SendRecv"]  # (2, 1, 0) per iteration
    assert agg["count"] == 1 and round(agg["busy_s"] * 1e9) == 10 * MS
    w = res["warnings"]
    assert len(w) == 3, w
    assert any("1 fwd: range(s) without an end" in x for x in w)
    assert any("device(s) [1]" in x and "analyzed device 0" in x for x in w)
    assert any("1 fwd: range(s) have kernels running past" in x for x in w)
    assert res["export_schema"] == {"EXPORT_SCHEMA_VERSION_MAJOR": "3", "EXPORT_SCHEMA_VERSION_MINOR": "23"}
    # forcing the other GPU sees only its gemm (B: busy all 50 ms) and its memcpy
    res1 = trace.analyze_sqlite(str(tmp_path / "rank0.sqlite"), device=1)
    b1 = {r["name"]: r for r in res1["ranges"]}["fwd:sf:4,4,1,3:1"]
    assert (ns(b1, "compute"), ns(b1, "comm"), ns(b1, "idle"), ns(b1, "memops")) == (50 * MS, 0, 0, 10 * MS)


def test_schema_variants(tmp_path):
    """Same timeline through the lean schema: identical numbers (no memops tables, no process ids)."""
    kernels = [k for k in KERNELS if k[4] != OTHER]  # without process ids it could not be told apart
    res = trace.analyze(write_db(tmp_path / "lean.sqlite", kernels=kernels, schema="minimal"))
    by = check_ranges(res, memops=False)
    assert by["fwd:sf:4,4,1,3:0"]["pid"] is None
    assert "ncclDevKernel_SendRecv(ncclDevComm *, unsigned long, ncclWork *)" in by["fwd:sf:4,4,1,3:0"]["nccl_by_name"]
    assert res["export_schema"] == {}
    assert len(res["warnings"]) == 3, res["warnings"]


def test_two_processes(tmp_path):
    """A report holding two processes: kernels never cross processes; each gets its own GPU."""
    p1, p2 = 11 << 24, 22 << 24
    nvtx = [(0, 10 * MS, 59, "fwd:dsp:0", False, p1 | 1), (0, 10 * MS, 59, "fwd:dsp:0", False, p2 | 5)]
    kernels = [(0, 10 * MS, 0, 7, p1, "gemm"),
               (0, 4 * MS, 1, 7, p2, "gemm"), (2 * MS, 6 * MS, 1, 13, p2, "sendrecv")]
    res = trace.analyze(write_db(tmp_path / "two.sqlite", kernels=kernels, nvtx=nvtx, memops=[]))
    s1, s2 = res["systems"]["dsp@pid11"], res["systems"]["dsp@pid22"]
    assert (s1["device"], ns(s1, "compute"), ns(s1, "comm"), ns(s1, "idle")) == (0, 10 * MS, 0, 0)
    assert (s2["device"], ns(s2, "compute"), ns(s2, "comm"), ns(s2, "overlap"), ns(s2, "exposed_comm"),
            ns(s2, "idle")) == (1, 4 * MS, 4 * MS, 2 * MS, 2 * MS, 4 * MS)
    assert res["warnings"] == ["fwd: ranges come from 2 processes; systems are keyed '<system>@pid<pid>'"]


def test_cli_table_and_json(tmp_path, capsys):
    db = write_db(tmp_path / "rank0.sqlite")
    out = tmp_path / "sub" / "breakdown.json"
    assert trace.main([db, "--json", str(out), "--per-iter"]) == 0
    cap = capsys.readouterr()
    rows = {line.split()[0]: line.split() for line in cap.out.splitlines() if line.split()}
    assert rows["sf:4,4,1,3"][1:] == ["3", "0.0500", "0.0400", "0.0100", "0.0100", "0.0000", "0.0050", "0.0050",
                                      "0.0100", "0.250", "1", "ok"]
    assert rows["intra:4,4"][1:] == ["1", "0.1000", "0.0500", "0.0600", "0.0100", "0.0500", "0.0000", "0.0000",
                                     "0.0000", "0.833", "1", "ok"]
    assert rows["fwd:sf:4,4,1,3:0"][1:] == ["1", "0.1000", "0.0750", "0.0400", "0.0200", "0.0200", "0.0050",
                                            "0.0050", "0.0050", "0.500", "3", "ok"]
    assert cap.err.count("[trace] warning:") == 3
    res = json.loads(out.read_text())
    check_ranges(res)
    check_systems(res)
    assert trace.main([db, "--tol", "0.001"]) == 0  # sf's 10 ms idle iteration now fails the identity check
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines() if line.split()}
    assert rows["sf:4,4,1,3"][-1] == "FAIL" and rows["intra:4,4"][-1] == "ok"


def test_module_entry_point(tmp_path):
    db = write_db(tmp_path / "rank0.sqlite")
    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-m", "scalefusion.bench.trace", db, "--json", str(tmp_path / "o.json")],
                       cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=600)
    assert p.returncode == 0, p.stderr
    assert "sf:4,4,1,3" in p.stdout and "intra:4,4" in p.stdout
    assert ns(json.loads((tmp_path / "o.json").read_text())["systems"]["intra:4,4"], "comm") == 60 * MS


FAKE_NSYS = """#!/bin/sh
echo "$@" >> "$FAKE_NSYS_LOG"
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift; fi
  shift
done
if [ -n "$FAKE_NSYS_FAIL" ]; then echo partial > "$out"; echo "fake export error"; exit 3; fi
cp "$FAKE_NSYS_TEMPLATE" "$out"
"""


def test_export_from_nsys_rep(tmp_path, monkeypatch):
    template = write_db(tmp_path / "template.sqlite")
    rep = tmp_path / "bench.rank0.nsys-rep"
    rep.write_bytes(b"not a real report")
    log, fake = tmp_path / "nsys.log", tmp_path / "fake-nsys"
    fake.write_text(FAKE_NSYS)
    fake.chmod(0o755)
    monkeypatch.setenv("NSYS", str(fake))
    monkeypatch.setenv("FAKE_NSYS_LOG", str(log))
    monkeypatch.setenv("FAKE_NSYS_TEMPLATE", template)
    monkeypatch.delenv("FAKE_NSYS_FAIL", raising=False)
    sq = tmp_path / "bench.rank0.sqlite"

    res = trace.analyze(str(rep))
    assert res["sqlite"] == str(sq) and sq.is_file() and res["report"] == str(rep)
    check_ranges(res)
    calls = log.read_text().splitlines()
    assert len(calls) == 1
    argv = calls[0].split()
    assert argv[:6] == ["export", "--type", "sqlite", "--force-overwrite", "true", "-o"]
    assert argv[6].endswith(".sqlite") and argv[7] == str(rep)

    trace.analyze(str(rep))                         # up to date: not exported again
    trace.analyze(str(tmp_path / "bench.rank0"))    # the -o prefix nsys was given also resolves
    assert len(log.read_text().splitlines()) == 1
    t = sq.stat().st_mtime
    os.utime(str(rep), (t + 10, t + 10))            # report newer than its export: exported again
    trace.analyze(str(rep))
    assert len(log.read_text().splitlines()) == 2

    sq.unlink()
    monkeypatch.setenv("FAKE_NSYS_FAIL", "1")       # failed export: error; no partial X.sqlite left behind
    with pytest.raises(trace.TraceError, match=r"exit 3(.|\n)*fake export error"):
        trace.analyze(str(rep))
    assert sorted(p.name for p in tmp_path.glob("bench.rank0*")) == ["bench.rank0.nsys-rep"]
    monkeypatch.setenv("NSYS", str(tmp_path / "no-such-nsys"))
    with pytest.raises(trace.TraceError, match="cannot run"):
        trace.analyze(str(rep))


def test_errors(tmp_path, capsys):
    db = write_db(tmp_path / "nofwd.sqlite", nvtx=[(0, 10 * MS, 59, "spatial0", False, TID)], memops=[])
    with pytest.raises(trace.TraceError, match="no NVTX range starting with 'fwd:'"):
        trace.analyze(db)
    assert trace.main([db]) == 2
    assert "[trace] error:" in capsys.readouterr().err
    db = write_db(tmp_path / "nokernels.sqlite", kernel_table=False, memops=[])
    with pytest.raises(trace.TraceError, match="no CUPTI_ACTIVITY_KIND_KERNEL table"):
        trace.analyze(db)
    with pytest.raises(trace.TraceError, match="no such file"):
        trace.analyze(str(tmp_path / "missing.sqlite"))
    assert not (tmp_path / "missing.sqlite").exists()  # opened read-only: nothing created
    junk = tmp_path / "junk.sqlite"
    junk.write_text("not a database")
    with pytest.raises(trace.TraceError):
        trace.analyze(str(junk))
