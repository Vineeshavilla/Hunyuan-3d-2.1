# get the development image from nvidia cuda 12.4 (using devel for full CUDA toolkit)
FROM nvidia/cuda:12.2.2-devel-ubuntu22.04

LABEL name="hunyuan3d21-custom" maintainer="hunyuan3d21"

# create workspace folder and set it as working directory
RUN mkdir -p /workspace
WORKDIR /workspace

# update package lists and install git, wget, vim, libegl1-mesa-dev, and libglib2.0-0
RUN apt-get update && apt-get install -y build-essential git wget vim libegl1-mesa-dev libglib2.0-0 unzip git-lfs

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends pkg-config libglvnd0 libgl1 libglx0 libegl1 libgles2 libglvnd-dev libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev cmake curl mesa-utils-extra libxrender1

# Install additional dependencies for compilation
RUN apt-get install -y libeigen3-dev python3-dev python3-setuptools libcgal-dev

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV LD_LIBRARY_PATH=/usr/lib64:$LD_LIBRARY_PATH
ENV PYOPENGL_PLATFORM=egl

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0"

# install conda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    chmod +x Miniconda3-latest-Linux-x86_64.sh && \
    ./Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/miniconda3 && \
    rm Miniconda3-latest-Linux-x86_64.sh

# update PATH environment variable
ENV PATH="/workspace/miniconda3/bin:${PATH}"

# initialize conda
RUN conda init bash

# Accept Anaconda TOS for required channels
RUN conda tos accept --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --channel https://repo.anaconda.com/pkgs/r

# create and activate conda environment (matching your local env name: hun3d-2.1)
RUN conda create -n hun3d-2.1 python=3.10 && echo "source activate hun3d-2.1" > ~/.bashrc
ENV PATH="/workspace/miniconda3/envs/hun3d-2.1/bin:${PATH}"

# Set conda to always auto-approve
RUN conda config --set always_yes true

RUN conda install Ninja
RUN conda install cuda -c nvidia/label/cuda-12.2.2 -y

# Update libstdcxx-ng to fix compatibility issues (auto-confirm)
RUN conda install -c conda-forge libstdcxx-ng -y

RUN pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# ===== KEY CHANGE: Copy local codebase instead of cloning =====
# Copy the entire codebase from build context
COPY . /workspace/Hunyuan3D-2.1/

# Install Python dependencies from requirements.txt
# Create a temporary requirements file without bpy (optional, requires Python 3.11+)
RUN grep -v "^bpy" /workspace/Hunyuan3D-2.1/requirements.txt > /tmp/requirements_no_bpy.txt && \
    pip install -r /tmp/requirements_no_bpy.txt && \
    rm /tmp/requirements_no_bpy.txt && \
    echo "Note: bpy (Blender Python) skipped - optional dependency requiring Python 3.11+"

# Install any missing packages that might have been skipped
RUN pip install timm pythreejs torchdiffeq deepspeed || \
    (echo "Warning: Some optional packages failed to install" && true)
     
# Install hy3dshape requirements if it exists
RUN if [ -f /workspace/Hunyuan3D-2.1/hy3dshape/requirements.txt ]; then \
    pip install -r /workspace/Hunyuan3D-2.1/hy3dshape/requirements.txt; \
    fi

# Install custom_rasterizer
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer && \
    export TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0" && \
    export CUDA_NVCC_FLAGS="-allow-unsupported-compiler" && \
    pip install -e .

# Install DifferentiableRenderer
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer && \
    bash compile_mesh_painter.sh

# Create ckpt folder in hy3dpaint and download RealESRGAN model if not exists
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint && \
    mkdir -p ckpt && \
    if [ ! -f ckpt/RealESRGAN_x4plus.pth ]; then \
        wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P ckpt; \
    fi

# Set working directory to the codebase
WORKDIR /workspace/Hunyuan3D-2.1

# Set global library paths to ensure proper linking at runtime
# Added torch lib path for better compatibility
ENV LD_LIBRARY_PATH="/workspace/miniconda3/envs/hun3d-2.1/lib:${LD_LIBRARY_PATH}:/workspace/miniconda3/envs/hun3d-2.1/lib/python3.10/site-packages/torch/lib"

RUN apt-get install -y libxi6 libgconf-2-4 libxkbcommon-x11-0 libsm6 libxext6 libxrender-dev

# Activate conda environment by default (matching your env name)
RUN echo "conda activate hun3d-2.1" >> ~/.bashrc
SHELL ["/bin/bash", "--login", "-c"]

# Exposing ports for Gradio (7860) and API server (8000)
EXPOSE 7860 8000

# Cleanup
RUN rm -f /workspace/*.zip && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Set default command
WORKDIR /workspace/Hunyuan3D-2.1
RUN mkdir -p gradio_cache output input
CMD ["python", "api_server.py"]