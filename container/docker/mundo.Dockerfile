# Images for Mundo's proxy world. Mundo's code is not copied in: the repo is mounted at run time.
# Built and used by scripts/docker/mundo.sh; see docs/mundo.md.
#   lite  CPU only: physics (MuJoCo), proxy frames (Mesa, software) and the browser viewer (viser). No torch.
#   gpu   lite + torch, transformers (SAM 3), Boxer/Pi3X packages and the Claude Code CLI: Shapes and reconstruction.
#         No model weights and no third-party code: both are in $WS and mounted.
FROM mambaorg/micromamba:2.10-ubuntu24.04 AS lite

# Mesa >= 26 and Python 3.11 as in Mundo's README (conda-forge); Mundo draws proxy frames with this Mesa.
RUN micromamba install -y -n base -c conda-forge python=3.11 "mesalib=26.3.2" "ffmpeg=7.*" \
    && micromamba clean -a -y

# Mundo's requirements.txt minus the renderer/reconstruction packages (torch, transformers, ...), plus viser.
RUN micromamba run -n base pip install --no-cache-dir \
    numpy==2.4.6 scipy==1.17.1 pillow==13.0.0 opencv-python-headless==5.1.0.95 shapely==2.2.0 \
    mujoco==3.17.0 PyOpenGL==4.0.0 viser==1.1.1

ENV PATH=/opt/conda/bin:$PATH MUNDO_MESA_PREFIX=/opt/conda


FROM lite AS gpu

# Node.js for the Claude Code CLI (Mundo's agent backend "claude" calls `claude -p`).
RUN micromamba install -y -n base -c conda-forge "nodejs=22.*" && micromamba clean -a -y \
    && npm install -g --no-fund --no-audit @anthropic-ai/claude-code@2.1.352 && npm cache clean --force

# SAM 3 runs through transformers (Mundo requires >= 5.15); torch for CUDA 12.8 (driver 620 on gib087).
RUN micromamba run -n base pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 \
    && micromamba run -n base pip install --no-cache-dir \
    transformers==5.27.1 accelerate==1.16.0 safetensors huggingface_hub==2.8.0
# SAM 3's image processor in transformers needs torchvision (the build that matches torch 2.11).
RUN micromamba run -n base pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
    torchvision==0.26.0 torch==2.11.0
# The rest of Mundo's requirements.txt, for the reconstruction (Boxer, Pi3X, video input); omegaconf for Pi3's DINOv2.
RUN micromamba run -n base pip install --no-cache-dir plyfile==1.1.5 einops==0.8.2 tqdm==4.70.2 dill==0.4.1 av==18.1.1 \
    omegaconf==2.4.0
# Boxer uses torch.compile, whose Triton backend builds a small C module at run time: it needs a C compiler.
RUN micromamba install -y -n base -c conda-forge "gcc=14.*" && micromamba clean -a -y && gcc --version | head -1
ENV CC=/opt/conda/bin/gcc
