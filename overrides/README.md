# Image overrides (QUEUE_FIX=1)

Copies of three files from the DAAAM image (`daaam-159f8da-d9283f2.sif`, DAAAM-ROS `b809646`),
changed only in queue sizes. `slurm/reference_run.sbatch` and `scripts/docker/run.sh` put them over
the image's copies when run with `QUEUE_FIX=1`; no rebuild.

| File | Image path | Change |
|---|---|---|
| `daaam_node.py` | `/opt/ros2_ws/src/daaam_ros/src/daaam_ros/nodes/daaam_node.py` | RGB/depth subscriber depth 10 → 100, `ApproximateTimeSynchronizer` queue 10 → 100 |
| `coda_dataset_input_config.yaml` | `/opt/ros2_ws/src/daaam_ros/config/hydra_ros_config/coda_dataset_input_config.yaml` | Hydra receiver `queue_size` default 10 → 200 |
| `hm3d_dataset_input_config.yaml` (used by EGG runs, `DATASET=egg`) | `/opt/ros2_ws/src/daaam_ros/config/hydra_ros_config/hm3d_dataset_input_config.yaml` | the same |

Why: DAAAM RUNNING.md (commit 508e8d5) says playback needs `input_queue_size: 100` (DAAAM) and
`queue_size: 100` (Hydra); the public DAAAM-ROS sets neither. With 10, Hydra integrated 301/8212
frames of CODa seq 0 at 1x (report `latex/reports/seq0_reference_run`). Hydra's queue is larger
than DAAAM's because DAAAM can lag by up to its own queue length (~10 s at 1x).
Changed lines are marked `QUEUE_FIX`. Diff against the image's copy to check nothing else differs.
