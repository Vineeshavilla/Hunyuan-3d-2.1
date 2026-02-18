#!/bin/bash
# Helper script to run demo.py with proper environment setup

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hun3d-2.1

# Set library paths
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

# Change to project directory
cd /media/ptg/Vineesha/Hunyuan3D-2.1

# Use the conda environment's Python explicitly
PYTHON_BIN="$CONDA_PREFIX/bin/python"

# Verify Python is correct
if [ ! -f "$PYTHON_BIN" ]; then
    echo "ERROR: Conda Python not found at $PYTHON_BIN"
    echo "Please activate the conda environment first"
    exit 1
fi

echo "Using Python: $PYTHON_BIN"
echo "Python version: $($PYTHON_BIN --version)"

# Run demo with the correct Python
$PYTHON_BIN demo.py "$@"

