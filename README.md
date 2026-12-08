# ScaleFusion replication (Open-Sora v1.2 ST-DiT, Polaris)

A lossless multi-GPU inference engine for Open-Sora v1.2's STDiT3-XL/2 that slices every
layer and every all-to-all so transfers run under layer compute, after
[ScaleFusion](https://proceedings.mlsys.org/paper_files/paper/2025/hash/a2fe4bb50fc6f3564cee1551d6309fea-Abstract-Conference.html)
(Yang et al., MLSys 2025). Run outputs and the generated result tables are not tracked here; the key
numbers are under [Replication results](#replication-results).

## Replication results

Correctness and the overlap mechanism reproduce. At 2 and 4 nodes ScaleFusion is on average 1.31×
and 1.34× faster than DSP with VideoSys's placement (the paper has 1.30× and 1.38× on the same
workloads) and 1.24× and 1.27× faster than a block-boundary DSP (paper: 1.30× and 1.37×). At 8 nodes
the default setting is slower than DSP on five of the eight workloads.

Measured on ALCF Polaris (A100 40 GB, 4 GPUs per node) in bf16 with classifier-free guidance
(B = 2). Latency is seconds per sampling step, which is one ST-DiT forward: the median of 3 to 5
timed forwards after warm-up (2 for 8 s 4k on one node). ScaleFusion runs at the paper's default
(N_T, N_S, L_T, L_S) = (4, 4, 1, 3), where N_T and N_S are the temporal and spatial slice counts and
L_T and L_S are the leading slices whose transfers start during the previous layer.

A Polaris node has 4 GPUs and a paper machine has 8, so no point matches the paper in both GPU count
and topology. Ratios are compared at equal machine count, where the same fraction of every all-to-all
crosses the network: 2 nodes (8 GPUs) against the paper's 2 machines (16 GPUs), and 4 nodes (16 GPUs)
against its 4 machines (32 GPUs). Absolute seconds are not compared. A ratio between two systems
always uses runs from the same allocation, because GPU speed differs between allocations.

The systems:

- **SF**: ScaleFusion, with intra-layer and inter-layer scheduling.
- **Intra-only**: the SF driver without inter-layer scheduling (L_T = L_S = 0).
- **DSP (VideoSys)**: DSP with the all-to-all placement of VideoSys, its reference implementation.
- **DSP (block)**: the SF driver with N_T = N_S = 1, which is one blocking all-to-all per layer, DSP
  as the paper draws it.
- **Open-Sora**: Open-Sora v1.2.0's own sequence parallelism, with the fix described under
  [Other findings](#other-findings).

### Against the paper's claims

| Claim | Paper | This replication |
|---|---|---|
| Output equals the single-GPU forward | lossless | 334 fp32 equivalence checks on 3, 4 and 8 GPUs, none failed; worst relative L2 error 2.1e-6 against a gate of 2e-5. bf16: 79 checks on 4 GPUs, worst 1.3e-2 against a gate of 3e-2 |
| Speedup over DSP, 2 machines | 1.32× mean, up to 1.52× | DSP (VideoSys): 1.31× mean (1.29–1.32×) on the 3 workloads it fits. DSP (block): 1.24× mean (1.16–1.29×) on 6 |
| Speedup over DSP, 4 machines | 1.40× mean, up to 1.58× | DSP (VideoSys): 1.34× mean (1.28–1.43×) on 3 workloads. DSP (block): 1.27× mean (1.17–1.36×) on 7 |
| Intra-layer scheduling alone, over DSP | 1.26× mean, up to 1.41× | over DSP (VideoSys): 1.25× mean (1.24–1.26×) on 2 nodes, 1.21× mean (1.11–1.37×) on 4 |
| Inter-layer scheduling on top of intra-layer | 1.08× mean, up to 1.13× | 1.04× mean (1.03–1.06×) on 2 nodes, 1.09× mean (1.05–1.16×) on 4 |
| Strong scaling against 1 machine | 1.93× on 2 machines, 3.60× on 4 | against 1 node: 1.94× mean (1.88–1.98×) on 2 nodes, 3.46× mean (3.00–3.82×) on 4 |
| Weak scaling efficiency | 97% on 2 machines, 103% on 4 | per doubling of video length and GPUs: 97% mean (94–99%) from 1 to 2 nodes, 91% mean (78–99%) from 2 to 4 |
| Peak memory below Open-Sora / below DSP | 1.28× / 1.87× mean, up to 1.43× / 2.33× | 2.9–3.2× / 2.7–3.2× on 2 nodes, on the 3 workloads the baselines fit |
| Runs where both baselines run out of memory | 64 s 1080p and 16 s 4k on 8 GPUs | reproduced on 8 GPUs: SF runs both; DSP in both placements and Open-Sora run out of memory |
| Exposed share of communication, intra-only | about 1/N = 0.25 by its formula; 0.26–0.39 in its Fig. 10 (32 GPUs) | 0.16–0.20 on 8 GPUs, 0.22–0.30 on 16 |
| Exposed share of communication, SF | about 1/(N_T·N_S) ≈ 0.06 by its formula | 0.01–0.03 on 8 GPUs, 0.05–0.13 on 16 |

- Means cover only the workloads where the baseline fits in memory, so fewer than the paper's
  eight. The tables below give the paper's value beside each measurement.
- The 2-node scaling figures use one-node and two-node runs from the same allocation. The 4-node
  scaling figures compare runs from different allocations and are less precise: the same one-node
  run differed by 2–5% between two allocations.
- Both baselines gather the full 1,152-channel hidden state at the end of the forward; SF gathers
  only the 32-channel output.
- Exposed communication is all-to-all time that is not hidden under compute.

### Per workload

Values above 1 mean SF is faster. OOM means out of memory on the 40 GB cards. Paper values are in
brackets or in their own column.

2 nodes (8 GPUs), beside the paper's 2-machine values:

| Workload | SF, s/step | DSP (VideoSys) ÷ SF | DSP (block) ÷ SF | Paper DSP ÷ SF | Intra-only ÷ SF [paper] | Open-Sora ÷ SF [paper] | SF peak, GiB |
|---|---|---|---|---|---|---|---|
| 8 s 1080p | 4.33 | 1.32 | 1.26 | 1.30 | 1.05 [1.06] | 1.94 [2.19] | 5.3 |
| 16 s 1080p | 8.41 | 1.32 | 1.27 | 1.34 | 1.05 [1.06] | 2.01 [2.28] | 8.2 |
| 32 s 1080p | 17.07 | OOM | 1.29 | 1.38 | 1.05 [1.08] | OOM [2.29] | 17.6 |
| 64 s 1080p | 36.60 | OOM | OOM | 1.52 | 1.06 [1.08] | OOM [2.35] | 36.9 |
| 8 s 2k | 8.81 | 1.29 | 1.23 | 1.27 | 1.04 [1.04] | 1.82 [2.01] | 7.6 |
| 16 s 2k | 17.14 | OOM | 1.25 | 1.29 | 1.05 [1.05] | OOM [2.05] | 13.3 |
| 8 s 4k | 28.74 | OOM | 1.16 | 1.20 | 1.04 [1.03] | OOM [1.72] | 13.4 |
| 16 s 4k | 57.18 | OOM | OOM | 1.31 | 1.03 [1.04] | OOM [1.72] | 26.0 |

Where they fit (8 s 1080p, 16 s 1080p, 8 s 2k), DSP (VideoSys) peaks at 14.3, 25.9 and 23.2 GiB and
Open-Sora at 15.4, 25.9 and 23.2 GiB.

4 nodes (16 GPUs), beside the paper's 4-machine values:

| Workload | SF, s/step | DSP (VideoSys) ÷ SF | DSP (block) ÷ SF | Paper DSP ÷ SF | Intra-only ÷ SF [paper] | SF peak, GiB |
|---|---|---|---|---|---|---|
| 8 s 1080p | 2.42 | 1.43 | 1.34 | 1.36 | 1.05 [1.13] | 4.0 |
| 16 s 1080p | 5.53 | 1.31 | 1.17 | 1.44 | 1.13 [1.11] | 5.0 |
| 32 s 1080p | 9.53 | OOM | 1.36 | 1.48 | 1.09 [1.12] | 11.2 |
| 64 s 1080p | 17.36 | OOM | OOM | 1.58 | 1.11 [1.12] | 14.1 |
| 8 s 2k | 5.30 | 1.28 | 1.19 | 1.33 | 1.16 [1.10] | 5.1 |
| 16 s 2k | 9.69 | OOM | 1.31 | 1.42 | 1.07 [1.10] | 7.4 |
| 8 s 4k | 14.85 | OOM | 1.24 | 1.26 | 1.08 [1.08] | 7.7 |
| 16 s 4k | 29.00 | OOM | 1.27 | 1.31 | 1.07 [1.07] | 14.1 |

### Mechanism

The exposed shares come from Nsight Systems traces of every rank, read on the critical rank (the
one with the most compute). DSP exposes all of its communication. For 8 s 1080p on 8 GPUs, a traced
DSP (block) step takes 5.52 s with 1.40 s of exposed communication, intra-only 4.61 s with 0.24 s,
and SF 4.42 s with 0.02 s.

Around the default setting latency is nearly flat on 2 nodes, as in the paper. The best intra-only
configuration is 0.3–1.2% faster than N = 4 (paper: 2.7% on average), and the best (N, L_S) is
0.0–0.4% faster than (4, 4, 1, 3) (paper: 0.7%). On 4 nodes the best configurations are 1.9–15.3%
and 2.5–4.4% faster than the defaults.

### 8 nodes (32 GPUs)

Eight nodes is beyond the paper's largest machine count, and the default setting stops working for
most workloads there. SF is faster than DSP on three of the eight: 16 s 1080p (1.55× over DSP
(VideoSys), 1.67× over DSP (block)), 16 s 2k (1.43× over DSP (block)) and 32 s 1080p (1.14× over DSP
(block)). It is slower on the other five, for two reasons:

1. **Mostly-empty temporal slices.** An 8 s video has 60 latent frames, so with 32 ranks and N_T = 4
   most ranks hold no frame of a given slice and every T→S all-to-all becomes many-to-few. The three
   8 s workloads take 30 s (1080p), 67 s (2k) and 117 s (4k) per step, against 2.6–14.5 s for DSP.
   Capping N_T at ceil(T / P), an opt-in flag, brings 8 s 1080p to 1.77 s (1.59× over DSP (block),
   2.00× over DSP (VideoSys)) and 8 s 2k to 3.82 s (1.83× and 1.84×). 8 s 4k stays slower than DSP
   even when capped (15.3 s against 14.0 s), for the second reason.
2. **Small per-peer messages.** With 32 ranks each block all-to-all moves about 1 MB per peer pair,
   at 3–4× lower throughput than one large all-to-all, so communication takes longer than compute
   and cannot be hidden. 64 s 1080p takes 28.9 s against 18.6 s for DSP (block), and 16 s 4k takes
   27.6 s against 23.3 s. Fewer, merged blocks only reach parity: 1.08× and 1.00× over DSP (block).

### Other findings

- **Open-Sora v1.2.0's own sequence parallelism is not lossless under classifier-free guidance.**
  With B = 2 its cross-attention mixes the two samples, and the stock output is 4.6e-2 (relative L2,
  fp32, 8 GPUs) away from the single-GPU forward. `baselines/os_ulysses.py` fixes the layout with
  `fix_xattn=True`, which brings the error to 1.2e-6 and moves the same bytes, so it is what the
  tables time as Open-Sora.
- **A step runs at the pace of its slowest GPU.** In one allocation one GPU ran identical kernels
  21–26% slower than its neighbours, and every collective waited for it: 8 s 1080p on 8 GPUs took
  5.52 s there and 4.33 s in a uniform allocation. `bench/gpu_probe.py` records per-GPU speed.
- **Measured all-to-all throughput** across two nodes: 22.5 GB/s of node injection with the AWS OFI
  NCCL plugin, 4.9 GB/s over plain sockets.

### Limits

- Absolute seconds are not matched, because no Polaris point has the paper's GPU count and topology
  at once. Only ratios are compared.
- Three 2-node workloads were repeated on a second node pair and agreed within 2%. The 4- and 8-node
  numbers come from one measurement campaign each.
- Open-Sora is not compared beyond 2 nodes. Its 4-node runs came from an allocation with uneven GPU
  speed and are not reported, and with 16 heads it cannot run on 32 GPUs.
- The sensitivity sweeps were not run on 32 GPUs.

## Layout

```text
scalefusion/
  partition.py        PartitionTable(T, S, P, NT, NS): jagged slice-then-shard table
  comm.py             block all-to-all T->S / S->T; flat per-peer buffers; async handles; wait_cat
  schedule.py         run_blocks(): the corrected Algorithm 1 (intra- + inter-layer scheduling)
  adapter.py          ScaleFusionSTDiT3: sharded prologue, STDiT3Block calls per slice, 32-channel epilogue gather
  dist_utils.py       process-group setup for mpiexec (Cray PALS) or torchrun launches
  baselines/
    os_ulysses.py     Open-Sora's own sequence parallelism (+ opt-in fix of its B>1 cross-attention layout)
    dsp_ref.py        DSP with VideoSys's placement (A2A around spatial self-attention)
  bench/
    m0_comm.py        M0: A2A GB/s, zero-size pieces, non-blocking wait, overlap smoke test
    step.py           timed forwards: warm-up, barriers, block-stack events, peak memory
    sweep.py          experiment matrix -> agent tasks
    trace.py          nsys export -> compute / overlap / communication
    report.py         raw run outputs -> results/RESULTS.md and results/summary.json (not tracked)
    gpu_probe.py      per-GPU speed of an allocation (GEMM and memory-bound kernels)
    gpu_model_probe.py   sustained per-GPU speed on the stock model, no communication
    hostsync_probe.py    finds host synchronization inside the forward
    make_text_embedding.py   cache one T5-XXL prompt embedding
  sim/
    schedule_sim.py   numpy simulation of P ranks (corrected vs printed Algorithm 1)
    timing_model.py   two-stream timing model (exposed-communication formulas)
  os_import.py        imports Open-Sora's STDiT3 without its training/VAE stack
  workloads.py        the 8 paper workloads + small test shapes, fixed inputs
tests/
  test_partition.py  test_schedule_cpu.py  test_trace.py   (CPU, pytest)
  test_a2a_roundtrip.py  test_equivalence.py                (GPU, one process per GPU)
scripts/
  env.sh  setup_env.sh  download_weights.sh  launch.sh  nsys_wrap.sh  snapshot.sh  task.sh
  pbs/agent_node.pbs  pbs/m0_comm.pbs
```

## Environment (Polaris)

`scripts/setup_env.sh` builds the pinned stack in `$SF_FAST/envs/sf-py39` on Eagle
(home is nearly at quota): Python 3.9, torch 2.2.2+cu121 (NCCL 2.19.3), xformers 0.0.25.post1,
flash-attn 2.5.8 (prebuilt wheel), transformers 4.36.2, colossalai 0.3.7, Open-Sora v1.2.0
editable (`--no-deps`). `scripts/download_weights.sh` fetches `hpcai-tech/OpenSora-STDiT-v3`
and the T5-XXL encoder. `source scripts/env.sh` sets every path, `TORCH_NCCL_AVOID_RECORD_STREAMS=1`,
unsets `TORCH_NCCL_BLOCKING_WAIT`, and `sf_net_setup` selects the AWS OFI NCCL plugin
(`SF_NET=ofi`, ALCF's settings) or plain sockets (`SF_NET=socket`).

## Running

GPU work runs on debug-queue nodes through a small work-queue executor: `scripts/pbs/agent_node.pbs`
runs task scripts dropped by `scripts/task.sh NAME` into `$SF_FAST/jobq/inbox` (from the code
snapshot published by `scripts/snapshot.sh`) until its walltime ends, so one allocation serves many
test/fix iterations. Examples:

```bash
scripts/snapshot.sh
scripts/task.sh 10_eq <<'EOF'
scripts/launch.sh 1 -- python $SF_ROOT/tests/test_equivalence.py --precision fp32
EOF
python -m scalefusion.bench.sweep e2e --nodes 2,4,8 --queue
qsub scripts/pbs/agent_node.pbs                       # debug: 1-2 nodes
qsub -q debug-scaling -l select=8:system=polaris scripts/pbs/agent_node.pbs   # up to 10 nodes
```

Inside an allocation, `scripts/launch.sh NODES -- python -m scalefusion.bench.step --workload 8s-1080p
--systems "sf;intra;dsp;os-fix;dsp-vs"` times one workload on `4*NODES` GPUs.

`python -m scalefusion.bench.report` distills the raw outputs under `$SF_RUNS` into
`results/RESULTS.md` and `results/summary.json`. `results/` is git-ignored.
