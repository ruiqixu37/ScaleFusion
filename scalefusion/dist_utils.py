"""Process-group setup for mpiexec (Cray PALS) or torchrun launches."""
import datetime
import os

import torch
import torch.distributed as dist


def env_rank():
    rank = int(os.environ.get("PMI_RANK", os.environ.get("RANK", 0)))
    world = int(os.environ.get("PMI_SIZE", os.environ.get("WORLD_SIZE", 1)))
    local = int(os.environ.get("PALS_LOCAL_RANKID", os.environ.get("LOCAL_RANK", 0)))
    return rank, world, local


def init_distributed(timeout_s=900):
    """Init NCCL on WORLD; one process per GPU. Returns (rank, world, local_rank, device)."""
    for var in ("TORCH_NCCL_BLOCKING_WAIT", "NCCL_BLOCKING_WAIT"):
        if os.environ.get(var) not in (None, "", "0"):
            raise RuntimeError(f"{var} must be unset: it makes work.wait() block the host (rule 1 in scalefusion/comm.py)")
    rank, world, local = env_rank()
    torch.cuda.set_device(local % max(torch.cuda.device_count(), 1))
    device = torch.device("cuda", torch.cuda.current_device())
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29511")
        kw = {}
        if os.environ.get("SF_NCCL_HIPRIO") == "1":
            # NCCL stream at high priority, so transfer kernels get SMs ahead of compute
            # kernels that run on the default stream (reviewer finding ASYNC-2)
            opts = dist.ProcessGroupNCCL.Options()
            opts.is_high_priority_stream = True
            kw["pg_options"] = opts
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            rank=rank,
            world_size=world,
            timeout=datetime.timedelta(seconds=timeout_s),
            **kw,
        )
    return rank, world, local, device


def barrier_sync(device=None):
    torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()
    torch.cuda.synchronize(device)


def log0(*args, **kw):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kw, flush=True)


def allreduce_max(value, device):
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()
