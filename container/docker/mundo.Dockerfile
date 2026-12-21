# Small CPU image for Mundo's proxy world: physics (MuJoCo), proxy frames (Mesa, software) and the browser
# viewer (viser). No torch, no model weights. Mundo's code is not copied in: the repo is mounted at run time.
# Built and used by scripts/docker/mundo.sh; see docs/mundo.md.
FROM mambaorg/micromamba:2.10-ubuntu24.04

# Mesa >= 26 and Python 3.11 as in Mundo's README (conda-forge); Mundo draws proxy frames with this Mesa.
RUN micromamba install -y -n base -c conda-forge python=3.11 "mesalib=26.3.2" "ffmpeg=7.*" \
    && micromamba clean -a -y

# Mundo's requirements.txt minus the renderer/reconstruction packages (torch, transformers, ...), plus viser.
RUN micromamba run -n base pip install --no-cache-dir \
    numpy==2.4.6 scipy==1.17.1 pillow==13.0.0 opencv-python-headless==5.1.0.95 shapely==2.2.0 \
    mujoco==3.17.0 PyOpenGL==4.0.0 viser==1.1.1

ENV PATH=/opt/conda/bin:$PATH MUNDO_MESA_PREFIX=/opt/conda
