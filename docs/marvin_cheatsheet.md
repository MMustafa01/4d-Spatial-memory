# Marvin cheatsheet

Common commands for the Uni Bonn HPC cluster Marvin, each with a one-line explanation. Facts were checked on the cluster between 5 and 17 Dec 2026. Anything marked **check** was not verified; the official wiki is wiki.hpc.uni-bonn.de. For the DAAAM pipeline itself, see [apptainer.md](apptainer.md).

## Rules
- **Nothing heavy on the login nodes**, not even `apptainer exec`. Anything that computes goes into a Slurm job; on the login node, only edit, submit, look at files and run `git`.
- Data lives in the workspace (`$WS`), not in `$HOME`.
- Medium queues: at most one running job per user. Always request memory explicitly (`--mem`): the default is only 3900 MB per CPU.
- GPU nodes are shared with other users: give each job its own ROS domain (the run jobs do this).

## Access
```bash
ssh marvin                     # alias in ~/.ssh/config: marvin.hpc.uni-bonn.de, user s08smust_hpc
```
Login nodes run AlmaLinux 9.6. **check:** whether access needs the uni network or VPN from outside.

## Workspaces (scratch space for data)
There is no `$SCRATCH`. Scratch space comes from hpc-workspace on Lustre (`/lustre/scratch/data`). A workspace lives at most 90 days and can be extended 3 times. After it expires, its data is kept for 21 more days, then deleted.

| Command | What it does |
|---|---|
| `ws_allocate daaam 90` | create workspace `daaam` for 90 days; prints its path |
| `ws_allocate -F mlnvme daaam_fast 30` | the same on the NVMe filesystem (**check** its limits first) |
| `ws_list` | your workspaces, with remaining days and extensions left |
| `ws_find daaam` | path of workspace `daaam` (`export WS=$(ws_find daaam)` in `~/.bashrc`) |
| `ws_extend daaam 90` | extend by 90 days (uses one of the 3 extensions) |
| `ws_release daaam` | release it; the data is deleted later. **Irreversible in practice: think first.** |

Our workspace: `/lustre/scratch/data/s08smust_hpc-daaam`, created 5 Dec 2026, expires 5 Mar 2027.

Disk usage:
```bash
lfs df -h /lustre/scratch                 # fill level of each Lustre target; >95 % means writes may fail
lfs quota -u $USER /lustre/scratch        # your usage (showed 0 = no per-user limit, Dec 2026)
du -sh --apparent-size $WS/*              # real data size; on disk files took ~2.5x this in Dec 2026
```
On 15 Dec 2026 Lustre was full cluster-wide, and outputs were written as 0-byte files. Run `lfs df` before long runs.

## Slurm: partitions
| Partition | Hardware | Use for |
|---|---|---|
| `intelsr_*` | CPU nodes | builds, downloads, bag building |
| `mlgpu_*` | 8 × A40 48 GB per node | DAAAM runs, depth, engines (our GPU) |
| `sgpu_*` | 4 × A100 80 GB per node | not used (engines are tied to the A40) |
| `lm_*`, `vlm_*` | large-memory nodes | **check** |

Each partition comes as `_devel` (max 1 h, max 2 nodes on mlgpu), `_short`, `_medium` and `_long`. See the time limits with `sinfo -o "%P %l"`.

## Slurm: submitting
```bash
sbatch job.sbatch [args]                       # submit; prints the job id
sbatch --parsable job.sbatch                   # print only the id (for dependencies)
sbatch --time=02:00:00 --mem=64G job.sbatch    # override the #SBATCH lines in the file
VAR=x sbatch job.sbatch                        # the environment is passed on to the job
sbatch --dependency=afterok:<id> job.sbatch    # start only after job <id> succeeded
#SBATCH --dependency=singleton                 # one job with this name at a time
#SBATCH --gres=gpu:a40:1                       # one A40 (checked working syntax)
#SBATCH --output=logs/%x-%j.out                # log file: <job name>-<job id>.out
```
Short interactive shell on a GPU node, for debugging (**check** that interactive jobs are allowed on `_devel`):
```bash
srun -p mlgpu_devel --gres=gpu:a40:1 --cpus-per-task=4 --mem=32G --time=00:30:00 --pty bash
```

## Slurm: watching and managing
| Command | What it does |
|---|---|
| `squeue -u $USER` | your pending and running jobs; the last column gives the reason a job waits |
| `squeue -u $USER --start` | estimated start times of pending jobs |
| `scontrol show job <id>` | everything about one job (node, limits, dependency, reason) |
| `scancel <id>` | cancel a job (`scancel -u $USER` cancels all of yours: careful) |
| `sacct -j <id> --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode` | finished jobs: state, run time, peak memory |
| `sacct -u $USER -S today` | your jobs since midnight |
| `sinfo -p mlgpu_short` | node states in a partition (idle / mix / alloc / drain) |
| `scontrol show reservation` | reservations, e.g. maintenance (`MK_Sec__Maintenance` on 17 Dec 2026) |
| `tail -f logs/<name>-<id>.out` | follow a running job's output |

Common pending reasons:
- `Priority` / `Resources`: waiting for a free GPU;
- `Dependency`: waiting for another job;
- `ReqNodeNotAvail, Reserved for maintenance`: a maintenance hold.

## Apptainer (on Marvin: always inside a job)
Apptainer 1.4.2 is installed system-wide (no module). `--fakeroot` builds work.

| Command | What it does |
|---|---|
| `apptainer exec --nv --bind $WS img.sif cmd` | run `cmd` in the image; `--nv` passes the GPU in, `--bind` mounts a path (`$HOME` and `/tmp` are mounted by default) |
| `apptainer exec --bind /host/path:/in/image img.sif cmd` | mount a host path at another path inside the image (how `QUEUE_FIX` and the checkpoints get in) |
| `apptainer shell --nv img.sif` | interactive shell in the image (in an `srun --pty` session, not on the login node) |
| `apptainer build --fakeroot out.sif recipe.def` | build an image (`slurm/build.sbatch` does this on a CPU node) |
| `apptainer exec img.sif cat /opt/build_info.txt` | which commits an image was built from |

Set `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` to the workspace or the node's `/tmp` (they're set in `~/.bashrc`), never to `$HOME`. Images are tens of GB.

## Copying data
```bash
rsync -aP marvin:/lustre/scratch/data/s08smust_hpc-daaam/runs/<run>/output/ ./<run>/   # from the laptop
du -sh --apparent-size <path>                     # size first; big copies go to an external disk
```
