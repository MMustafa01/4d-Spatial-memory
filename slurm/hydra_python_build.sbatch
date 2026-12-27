#!/bin/bash
#SBATCH --job-name=hydra-python
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Builds Hydra's Python bindings (hydra_python) for the no-ROS runner (slurm/noros_run.sbatch, which runs
# DAAAM's scripts/run_pipeline.py, RUNNING.md §5) into $WS/pyext/<image>/. The image is not changed: the
# run job puts that folder on PYTHONPATH.
# Why: Hydra builds the bindings only with -DHYDRA_ENABLE_PYTHON=ON, which neither DAAAM's install.sh nor
# container/daaam.def sets, so the image has no hydra_python.
# Same Hydra as the ROS runs: the bindings come from the Hydra checkout inside the image (pinned in
# repos.lock.yaml) and link against the image's libhydra; Khronos is loaded as the same plugin library.
# Build deps are taken as of the image build date (uv --exclude-newer), so pybind11 matches the one that
# built spark_dsg's bindings (scene graphs pass between the two modules); the job checks this.
# CPU only, ~5-10 min. FORCE=1 rebuilds.
#   sbatch slurm/hydra_python_build.sbatch     (or from a fetched branch: git show <commit>:slurm/hydra_python_build.sbatch | sbatch)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
WS=${WS:-$(ws_find daaam)}
IMG=$(readlink -f "$WS/images/daaam.sif")
TAG=$(basename "$IMG" .sif)
BUILT=$(sed -n 's/^built: *//p' "$WS/images/$TAG.build_info.txt")
OUT=$WS/pyext/$TAG
if [ -d "$OUT/hydra_python" ] && [ "${FORCE:-0}" != "1" ]; then echo "already built: $OUT (FORCE=1 rebuilds)"; exit 0; fi
TMP=/tmp/${USER}_hydra_python_${SLURM_JOB_ID}
mkdir -p "$TMP" "$WS/pyext"
rm -rf "$OUT.partial"
trap 'rm -rf "$TMP"' EXIT
echo "job $SLURM_JOB_ID on $(hostname), $(date); image $IMG (built $BUILT)"
export OUT BUILT TMP NCPU=${SLURM_CPUS_PER_TASK:-8}

apptainer exec --bind "$WS" --bind "$TMP" "$IMG" bash -c '
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 TMPDIR=$TMP
SRC=/opt/ros2_ws/src/hydra
test -f "$SRC/pyproject.toml" || { echo "ERROR: no Hydra source at $SRC"; ls /opt/ros2_ws/src; exit 1; }
HYDRA_COMMIT=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)
echo "hydra source: $SRC @ $HYDRA_COMMIT"
python3 -c "import hydra_python" 2>/dev/null && echo "NOTE: the image already has hydra_python" || true

# Build deps as of the image build date, outside the target.
BD=$TMP/builddeps
uv pip install --quiet --target "$BD" --exclude-newer "$BUILT" pybind11 scikit-build-core
PYB=$(PYTHONPATH=$BD python3 -c "import pybind11; print(pybind11.__version__)")
echo "pybind11 $PYB (newest before $BUILT)"

# hydra_python itself, against the installed Hydra (found through the sourced workspace).
PYTHONPATH=$BD CMAKE_ARGS="-Dpybind11_DIR=$(PYTHONPATH=$BD python3 -m pybind11 --cmakedir)" \
    CMAKE_BUILD_PARALLEL_LEVEL=$NCPU \
    pip install --no-build-isolation --no-deps --target "$OUT.partial" "$SRC" > "$TMP/pip_build.log" 2>&1 \
    || { tail -60 "$TMP/pip_build.log"; exit 1; }
tail -3 "$TMP/pip_build.log"
# Runtime deps the image lacks (the rest of both pyproject.tomls is installed: numpy, scipy, click, pandas, ...;
# rosbags is imported only for ROS1 bags). Importing hydra_python prints "Cannot register already existent
# type" errors (27 Dec, job 29735181): Hydra registers some types from headers, and pybind11 builds the
# bindings with hidden symbols, so they register a second time; the first registration stays in force.
uv pip install --target "$OUT.partial" --exclude-newer "$BUILT" --no-deps distinctipy sortedcontainers \
    "spark_dataset_interfaces @ git+https://github.com/MIT-SPARK/spark_dataset_interfaces"

# Checks: import, DAAAM sees it, Khronos plugin loads, same pybind11 internals as spark_dsg.
export PYTHONPATH=$OUT.partial:${PYTHONPATH:-}
python3 - <<EOF
import re, sys
import hydra_python, spark_dsg
print("hydra_python:", hydra_python.__file__)
from daaam.hydra.integration import HYDRA_AVAILABLE
assert HYDRA_AVAILABLE, "daaam.hydra.integration could not import hydra_python"
from daaam.hydra.runner import HydraPipelineRunner
with hydra_python.external_plugins("khronos"):
    print("khronos plugin: loaded")
def internals(prefix):
    # the loaded extension modules (spark_dsg is an editable install: its .so is not in the package dir)
    sos = {m.__file__ for n, m in list(sys.modules.items())
           if n.split(".")[0] == prefix and str(getattr(m, "__file__", "")).endswith(".so")}
    print(prefix, "extension modules:", sorted(sos))
    ids = set()
    for so in sos:
        ids |= set(re.findall(rb"__pybind11_internals_v[0-9A-Za-z_]+", open(so, "rb").read()))
    return ids
a, b = internals("spark_dsg"), internals("hydra_python")
print("pybind11 internals spark_dsg:", a, "hydra_python:", b)
assert a and a == b, "pybind11 internals differ: scene graphs cannot pass between spark_dsg and hydra_python"
print("CHECKS OK")
EOF
{ echo "built:          $(date -u +%FT%TZ) (job $SLURM_JOB_ID)"
  echo "image:          $(basename $OUT)"
  echo "hydra_commit:   $HYDRA_COMMIT"
  echo "pybind11:       $PYB (uv --exclude-newer $BUILT)"
  uv pip freeze --path "$OUT.partial" 2>/dev/null | sed "s/^/package:        /" || true
} > "$OUT.partial/BUILD_INFO.txt"
'
rm -rf "$OUT"; mv "$OUT.partial" "$OUT"
cat "$OUT/BUILD_INFO.txt"
echo "DONE: $OUT"
