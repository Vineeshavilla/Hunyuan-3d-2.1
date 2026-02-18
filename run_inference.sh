#!/bin/bash
# Helper script to run Hunyuan3D inference with correct Python environment

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hun3d-2.1

# Set library paths
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

# Change to project directory
cd /media/ptg/Vineesha/Hunyuan3D-2.1

# Run with conda Python
$CONDA_PREFIX/bin/python demo.py "$@"

