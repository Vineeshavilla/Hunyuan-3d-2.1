# Hunyuan3D 2.1 Setup Complete ✅

## Environment Setup Summary

Your conda environment `hun3d-2.1` has been successfully configured with:

### ✅ Installed Components

1. **PyTorch 2.5.1** with CUDA 12.1 support (compatible with system CUDA 12.2)
2. **Custom Rasterizer** - CUDA extension compiled and installed
3. **Differentiable Renderer** - Compiled
4. **RealESRGAN Model** - Downloaded for image super-resolution
5. **All Python Dependencies** - Installed (except `bpy` which is optional for Blender)

### 📝 Important Notes

1. **Library Path**: When running inference, you may need to set:
   ```bash
   export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
   ```

2. **bpy Package**: The `bpy==4.0` package (Blender Python) is not available for Python 3.10. This is optional and only needed if you want to use Blender integration.

### 🚀 Running Inference

#### Option 1: Simple Demo Script
```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hun3d-2.1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
cd /media/ptg/Vineesha/Hunyuan3D-2.1
python demo.py
```

#### Option 2: Gradio Web Interface
```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hun3d-2.1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
cd /media/ptg/Vineesha/Hunyuan3D-2.1
python gradio_app.py \
  --model_path tencent/Hunyuan3D-2.1 \
  --subfolder hunyuan3d-dit-v2-1 \
  --texgen_model_path tencent/Hunyuan3D-2.1 \
  --low_vram_mode
```

Then open your browser to `http://localhost:8080`

#### Option 3: Programmatic Usage
```python
import sys
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')

from PIL import Image
from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

# Generate shape
shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2.1')
image = Image.open('your_image.png').convert("RGBA")
mesh = shape_pipeline(image=image)[0]
mesh.export('output_mesh.glb')

# Generate texture
paint_config = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
paint_config.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
paint_config.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
paint_config.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"

paint_pipeline = Hunyuan3DPaintPipeline(paint_config)
textured_mesh = paint_pipeline(
    mesh_path="output_mesh.glb",
    image_path='your_image.png',
    output_mesh_path='output_textured.glb'
)
```

### 🔧 Troubleshooting

If you encounter library loading errors, make sure to:
1. Activate the conda environment: `conda activate hun3d-2.1`
2. Set the library path as shown above
3. Verify PyTorch: `python -c "import torch; print(torch.cuda.is_available())"`

### 📊 System Requirements Met

- ✅ Python 3.10
- ✅ PyTorch 2.5.1 with CUDA support
- ✅ CUDA 12.1/12.2 compatible
- ✅ GPU: RTX 3090 Ti (24GB VRAM) - Sufficient for inference
- ✅ All core dependencies installed

### 📚 Model Downloads

Models will be automatically downloaded from HuggingFace on first use:
- Shape model: `tencent/Hunyuan3D-2.1/hunyuan3d-dit-v2-1`
- Texture model: `tencent/Hunyuan3D-2.1/hunyuan3d-paintpbr-v2-1`

You're all set! 🎉

