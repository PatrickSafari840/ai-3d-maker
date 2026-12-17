#!/bin/bash
# install_hunyuan.sh: installs Hunyuan3D 2.1 in its own Python 3.10 venv (/content/venv_hy) on Colab. Safe to run again.
set -e
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET
step() { echo "STEP $1"; }
LOG=/tmp/install_hunyuan_full.log; : > $LOG
exec > >(tee -a $LOG) 2>&1
trap 'sleep 1; echo "---- error lines ----"; grep -iE "error|fatal|mismatch|no such|not found|unsupported|requires" $LOG | grep -v "^STEP" | tail -25' ERR

step "system libraries"
apt-get -qq -y install libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 > /dev/null 2>&1 || true
command -v uv > /dev/null || pip -q install uv

step "Hunyuan3D 2.1 code"
cd /content
[ -d Hunyuan3D-2.1 ] || git clone -q --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
if [ -x /content/venv_hy/bin/python ] && ! /content/venv_hy/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 10)'; then rm -rf /content/venv_hy; fi
[ -d /content/venv_hy ] || uv venv -q --python-preference only-managed -p 3.10 /content/venv_hy
PY=/content/venv_hy/bin/python
export VIRTUAL_ENV=/content/venv_hy PATH=/content/venv_hy/bin:$PATH
PIP="uv pip install -q --python $PY"
cd /content/Hunyuan3D-2.1

step "PyTorch 2.5.1"
$PIP torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
$PIP "setuptools<81" wheel ninja pybind11   # setuptools 81+ has no pkg_resources (needed by the texture code)

step "Python packages"
# the full list minus what this server does not use (gradio demo, deepspeed, cupy, open3d, pythreejs, slow mirrors)
# bpy 4.0 for Python 3.10 is only on Blender's own index
grep -v -E "extra-index-url|deepspeed|gradio|fastapi|uvicorn|pythreejs|cupy|open3d|^bpy" requirements.txt > /tmp/req_hy.txt
$PIP --no-build-isolation-package basicsr -r /tmp/req_hy.txt flask "setuptools<81" https://download.blender.org/pypi/bpy/bpy-4.0.0-cp310-cp310-manylinux_2_28_x86_64.whl

if ! $PY -c "import torch, custom_rasterizer" 2> /dev/null; then
step "CUDA 12 compiler"
# PyTorch 2.5.1 is built with CUDA 12.4; its extensions must be compiled with a CUDA 12 nvcc (Colab's may be newer)
CUDA12=""
for d in /usr/local/cuda-12.4 /usr/local/cuda-12.*; do [ -x "$d/bin/nvcc" ] && CUDA12="$d" && break; done
if [ -z "$CUDA12" ]; then
  pick() { apt-cache search --names-only '^cuda-nvcc-12-[0-9]+$' | awk '{print $1}' | sort -V | tail -1; }
  PKG=$(pick)
  if [ -z "$PKG" ]; then
    . /etc/os-release; REPO="ubuntu${VERSION_ID//./}"
    wget -q "https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/cuda-keyring.deb
    dpkg -i /tmp/cuda-keyring.deb > /dev/null && apt-get -qq update > /dev/null
    PKG=$(pick)
  fi
  V=${PKG#cuda-nvcc-}                     # e.g. 12-6
  apt-get -qq -y install "$PKG" "cuda-cudart-dev-$V" > /dev/null
  CUDA12=/usr/local/cuda-${V/-/.}
fi
V=$(basename $CUDA12); V=${V#cuda-}; V=${V/./-}   # e.g. 12-9
# PyTorch's headers include cuBLAS / cuSPARSE / cuSOLVER / cuRAND / cuFFT headers
[ -f $CUDA12/include/cusparse.h ] || apt-get -qq -y install libcublas-dev-$V libcusparse-dev-$V libcusolver-dev-$V libcurand-dev-$V libcufft-dev-$V cuda-nvtx-$V cuda-cudart-dev-$V > /dev/null
echo "using $CUDA12"
export CUDA_HOME=$CUDA12 PATH=$CUDA12/bin:$PATH TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)" MAX_JOBS=4

step "build the rasterizer (CUDA)"
(cd hy3dpaint/custom_rasterizer && $PIP --no-build-isolation .)
fi

step "build the mesh painter"
(cd hy3dpaint/DifferentiableRenderer && c++ -O3 -Wall -shared -std=c++11 -fPIC $($PY -m pybind11 --includes) mesh_inpaint_processor.cpp \
  -o mesh_inpaint_processor$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"))

step "RealESRGAN weights"
mkdir -p hy3dpaint/ckpt
[ -f hy3dpaint/ckpt/RealESRGAN_x4plus.pth ] || wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P hy3dpaint/ckpt

step "model weights (about 15 GB)"
$PY - <<'EOF'
from huggingface_hub import snapshot_download
import os
# the shape loader looks in ~/.cache/hy3dgen, the texture loader in the normal Hugging Face cache
snapshot_download('tencent/Hunyuan3D-2.1', allow_patterns=['hunyuan3d-dit-v2-1/*'], local_dir=os.path.expanduser('~/.cache/hy3dgen/tencent/Hunyuan3D-2.1'))
snapshot_download('tencent/Hunyuan3D-2.1', allow_patterns=['hunyuan3d-paintpbr-v2-1/*'])
snapshot_download('facebook/dinov2-giant', allow_patterns=['*.json', '*.safetensors', '*.txt'])
EOF

step "check"
$PY -c "import torch, custom_rasterizer, bpy, flask, pkg_resources; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "DONE"
