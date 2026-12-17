# make_nb.py: writes ai_3d_maker.ipynb = the free GPU server for the AI 3D Maker page (Hunyuan3D 2.1 + UniRig on Colab T4).
# Run: python make_nb.py   (then commit the .ipynb; the page links to it on GitHub)
import json, os
REPO = 'https://github.com/PatrickSafari840/ai-3d-maker'
SITE = 'https://patricksafari840.github.io/ai-3d-maker/'
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md(f"""# 🧊 AI 3D Maker: free GPU server
Picture ➜ 3D model (**Hunyuan3D 2.1**, PBR texture) ➜ bones (**UniRig**). The web page is here: {SITE}

1. **Runtime ▸ Change runtime type ▸ T4 GPU** (free).
2. **Runtime ▸ Run all**. The first start takes about **15 to 20 minutes** (it installs and downloads about 20 GB).
3. The last cell shows a link. Open it: the page connects to this Colab by itself.

Keep this tab open while you use the page. Free Colab stops after a few hours, or when the tab is idle too long.
Your models are only kept until Colab stops: download them.

*Powered by Tencent Hunyuan (Hunyuan3D 2.1, Tencent Hunyuan 3D 2.1 Community License: not for use in the EU, UK or South Korea)
and UniRig (VAST-AI-Research, MIT). Tencent is not affiliated with and does not endorse this tool.*""")

code("""#@title 1. Settings and GPU check
RIG = True  #@param {type:"boolean"}
#@markdown ☝️ Bones (UniRig) add about 5 minutes to the install.
import subprocess, os
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
if not gpu:
    raise SystemExit('❌ No GPU. Runtime ▸ Change runtime type ▸ T4 GPU, then Runtime ▸ Run all.')
print('GPU:', gpu)
print('Disk free:', subprocess.run('df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout.split()[3])
def sh(title, cmd):
    # runs one install step in bash; on error shows the end of its output
    import time
    t = time.time(); print('▶', title, end=' ... ', flush=True)
    p = subprocess.run(['bash', '-c', 'set -e\\n' + cmd], capture_output=True, text=True)
    open('/content/install.log', 'a').write(f'### {title}\\n' + p.stdout + p.stderr)
    if p.returncode:
        print('FAILED'); print((p.stdout + p.stderr)[-4000:]); raise SystemExit(f'❌ {title} failed (full log: /content/install.log)')
    print(f'ok ({time.time() - t:.0f} s)')""")

code("""#@title 2. Install Hunyuan3D 2.1 (about 8 minutes)
HYENV = 'unset UV_SYSTEM_PYTHON UV_PYTHON; cd /content/Hunyuan3D-2.1 && export VIRTUAL_ENV=/content/venv_hy PATH=/content/venv_hy/bin:$PATH\\n'
sh('system libraries', 'apt-get -qq -y install libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 > /dev/null 2>&1 || true; pip -q install uv')
sh('download Hunyuan3D 2.1 code', 'cd /content; [ -d Hunyuan3D-2.1 ] || git clone -q --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1; [ -d /content/venv_hy ] || UV_SYSTEM_PYTHON= uv venv -q --python-preference only-managed -p 3.10 /content/venv_hy')
sh('PyTorch 2.5.1', HYENV + 'uv pip install --python $VIRTUAL_ENV/bin/python -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 && uv pip install --python $VIRTUAL_ENV/bin/python -q setuptools wheel ninja pybind11')
# the full list minus what this server does not use (gradio demo, deepspeed, cupy, open3d, pythreejs, slow mirrors)
sh('Python packages', HYENV + 'grep -v -E "extra-index-url|deepspeed|gradio|fastapi|uvicorn|pythreejs|cupy|open3d" requirements.txt > /tmp/req_hy.txt && uv pip install --python $VIRTUAL_ENV/bin/python -q --no-build-isolation-package basicsr -r /tmp/req_hy.txt flask')
sh('build the rasterizer (CUDA)', HYENV + 'cd hy3dpaint/custom_rasterizer && uv pip install --python $VIRTUAL_ENV/bin/python -q --no-build-isolation .')
sh('build the mesh painter', HYENV + r\'\'\'cd hy3dpaint/DifferentiableRenderer && c++ -O3 -Wall -shared -std=c++11 -fPIC $(python -m pybind11 --includes) mesh_inpaint_processor.cpp -o mesh_inpaint_processor$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")\'\'\')
sh('RealESRGAN weights', HYENV + 'mkdir -p hy3dpaint/ckpt && ([ -f hy3dpaint/ckpt/RealESRGAN_x4plus.pth ] || wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P hy3dpaint/ckpt)')
sh('model weights (about 15 GB)', HYENV + \'\'\'python -c "
from huggingface_hub import snapshot_download
snapshot_download('tencent/Hunyuan3D-2.1', allow_patterns=['hunyuan3d-dit-v2-1/*', 'hunyuan3d-vae-v2-1/*', 'hunyuan3d-paintpbr-v2-1/*'])
snapshot_download('facebook/dinov2-giant', allow_patterns=['*.json', '*.safetensors', '*.txt'])
"\'\'\')
sh('check', HYENV + 'python -c "import custom_rasterizer, torch, bpy; print(torch.__version__)"')
print('✅ Hunyuan3D 2.1 ready')""")

code("""#@title 3. Install UniRig for bones (about 6 minutes; skipped if RIG is off)
if RIG:
    URENV = 'unset UV_SYSTEM_PYTHON UV_PYTHON; cd /content/UniRig && export VIRTUAL_ENV=/content/venv_ur PATH=/content/venv_ur/bin:$PATH\\n'
    sh('download UniRig code', 'cd /content; [ -d UniRig ] || git clone -q --depth 1 https://github.com/VAST-AI-Research/UniRig; [ -d /content/venv_ur ] || UV_SYSTEM_PYTHON= uv venv -q --python-preference only-managed -p 3.11 /content/venv_ur')
    sh('PyTorch 2.5.1 (UniRig)', URENV + 'uv pip install --python $VIRTUAL_ENV/bin/python -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124')
    sh('UniRig packages', URENV + 'grep -v -E "flash_attn|wandb" requirements.txt > /tmp/req_ur.txt && uv pip install --python $VIRTUAL_ENV/bin/python -q -r /tmp/req_ur.txt spconv-cu124 && uv pip install --python $VIRTUAL_ENV/bin/python -q torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.5.0+cu124.html && uv pip install --python $VIRTUAL_ENV/bin/python -q numpy==1.26.4')
    # the T4 has no flash-attention 2 and no fast bfloat16: use standard attention and float32
    sh('T4 settings', URENV + "sed -i 's/flash_attention_2/sdpa/' configs/model/*.yaml && sed -i 's/precision: bf16-mixed/precision: 32/' configs/task/*.yaml")
    sh('check', URENV + 'python -c "import bpy, spconv, torch_scatter, torch_cluster; print(1)"')
    print('✅ UniRig ready')
else:
    print('Bones skipped (RIG is off)')""")

code(f"""#@title 4. Start the server and get your link
import subprocess, time, re, secrets, urllib.request, os, json
from IPython.display import HTML, display
if os.path.isdir('/content/ai-3d-maker'):
    subprocess.run('cd /content/ai-3d-maker && git pull -q', shell=True)
else:
    subprocess.run('git clone -q --depth 1 {REPO} /content/ai-3d-maker', shell=True, check=True)
KEY = secrets.token_urlsafe(9)
subprocess.run('pkill -f ai-3d-maker/server/server.py; pkill -f cloudflared', shell=True)
env = dict(os.environ, ACCESS_KEY=KEY, PORT='8000')
srv = subprocess.Popen(['/content/venv_hy/bin/python', '/content/ai-3d-maker/server/server.py'], env=env,
                       stdout=open('/content/server.log', 'w'), stderr=subprocess.STDOUT)
if not os.path.exists('/content/cloudflared'):
    subprocess.run('wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared', shell=True)
subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8000'],
                 stdout=open('/content/tunnel.log', 'w'), stderr=subprocess.STDOUT)
URL = None
for _ in range(90):
    time.sleep(1)
    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open('/content/tunnel.log').read())
    if m: URL = m.group(0); break
ok = False
for _ in range(90):
    if srv.poll() is not None: break
    try:
        h = json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)); ok = True; break
    except Exception: time.sleep(2)
if not ok:
    print(open('/content/server.log').read()[-3000:]); raise SystemExit('❌ The server did not start (log above).')
for _ in range(30):
    try: urllib.request.urlopen(URL + '/health', timeout=5); break
    except Exception: time.sleep(2)
LINK = f'{SITE}?server={{URL}}&key={{KEY}}'
print('GPU:', h['gpu'], '| bones:', h['rig'])
print('Server:', URL)
print('Key:   ', KEY)
display(HTML(f'<p style="font-size:18px">✅ Ready. <a href="{{LINK}}" target="_blank"><b>Open AI 3D Maker</b></a><br>'
             f'<span style="font-size:13px">Keep this tab open. The link changes each time you start the notebook.</span></p>'))""")

code("""#@title 5. (If something goes wrong) show the server log
print(open('/content/server.log').read()[-6000:])""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai_3d_maker.ipynb')
json.dump(nb, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(out)
