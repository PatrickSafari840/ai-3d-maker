#!/bin/bash
# install_unirig.sh: installs UniRig (automatic bones) in its own Python 3.11 venv (/content/venv_ur) on Colab. Safe to run again.
set -e
unset UV_SYSTEM_PYTHON UV_PYTHON PIP_TARGET
step() { echo "STEP $1"; }
LOG=/tmp/install_unirig_full.log; : > $LOG
exec > >(tee -a $LOG) 2>&1
trap 'sleep 1; echo "---- error lines ----"; grep -iE "error|fatal|mismatch|no such|not found|unsupported|requires" $LOG | grep -v "^STEP" | tail -25' ERR
command -v uv > /dev/null || pip -q install uv

step "UniRig code"
cd /content
[ -d UniRig ] || git clone -q --depth 1 https://github.com/VAST-AI-Research/UniRig
if [ -x /content/venv_ur/bin/python ] && ! /content/venv_ur/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 11)'; then rm -rf /content/venv_ur; fi
[ -d /content/venv_ur ] || uv venv -q --python-preference only-managed -p 3.11 /content/venv_ur
PY=/content/venv_ur/bin/python
export VIRTUAL_ENV=/content/venv_ur PATH=/content/venv_ur/bin:$PATH
PIP="uv pip install -q --python $PY"
cd /content/UniRig

step "PyTorch 2.5.1"
$PIP torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

step "UniRig packages"
grep -v -E "flash_attn|wandb" requirements.txt > /tmp/req_ur.txt
$PIP -r /tmp/req_ur.txt spconv-cu124
$PIP torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
$PIP numpy==1.26.4

step "T4 settings"
# the T4 has no flash-attention 2 and no fast bfloat16: use standard attention and float32
sed -i 's/flash_attention_2/sdpa/' configs/model/*.yaml
sed -i 's/precision: bf16-mixed/precision: 32/' configs/task/*.yaml

# flash-attn does not support the T4: put a small stand-in (PyTorch attention) in its place
SITE=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
rm -rf "$SITE/flash_attn" && cp -r /content/ai-3d-maker/colab/flash_attn_shim/flash_attn "$SITE/"

step "check"
$PY -c "import bpy, spconv, torch_scatter, torch_cluster, torch, flash_attn; from flash_attn.modules.mha import MHA; print('torch', torch.__version__)"
echo "DONE"
