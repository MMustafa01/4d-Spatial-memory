"""Do the GPUs of this job talk to each other? Each process sums a 256 MB tensor over all GPUs a few times.
  timeout 180 python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/mundo/nccl_check.py
A hang here (the timeout ends it) means GPU-to-GPU transfers don't work on the node; NCCL_P2P_DISABLE=1 avoids them."""

import os
import time

import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
x = torch.ones(64 * 2**20, device="cuda")
dist.all_reduce(x)
assert float(x[0]) == dist.get_world_size() and float(x[-1]) == dist.get_world_size()
torch.cuda.synchronize()
tick = time.perf_counter()
for _ in range(10):
    dist.all_reduce(x)
torch.cuda.synchronize()
if rank == 0:
    print(f"nccl ok: {dist.get_world_size()} GPUs, {2.56 * 1.048576 / (time.perf_counter() - tick):.1f} GB/s all-reduce")
dist.destroy_process_group()
