# make_kaggle_nb.py: writes ai_3d_maker_kaggle.ipynb = the same free GPU server as the Colab notebook, for Kaggle.
# Kaggle gives 2 x T4 and 30 GB RAM: the notebook starts one server per GPU, so the page can make 2 models at once.
# It reuses the Colab install scripts: Kaggle runs as root, so it simply works in /content like Colab.
# Run: python make_kaggle_nb.py   (then commit the .ipynb; the page links to it on Kaggle)
import json, os
REPO = 'https://github.com/PatrickSafari840/ai-3d-maker'
SITE = 'https://patricksafari840.github.io/ai-3d-maker/'
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md(f"""# 🧊 AI 3D Maker: free GPU server on Kaggle
Picture ➜ 3D model (**Hunyuan3D 2.1**, PBR texture) ➜ bones (**UniRig**). The web page is here: {SITE}

Kaggle gives **2 GPUs** (T4 x2), so this notebook runs **2 servers**: the page makes 2 models at the same time.
You can use it together with the Colab notebook: the page shares the pictures between all connected GPUs.

1. Right side panel ▸ **Session options**: **Accelerator ▸ GPU T4 x2**, and **Internet ▸ on**.
   (Internet needs a phone-verified Kaggle account: Settings ▸ Phone verification, once.)
2. **Run All** (the ▶▶ button). The first start takes about **15 to 20 minutes** (it installs and downloads about 20 GB).
3. The last cell shows a link. Open it: the page connects to both Kaggle GPUs by itself.

Keep this tab open while the page works. Kaggle gives 30 GPU hours a week, at most 12 hours per session.
**When you are done, stop the session** (⏻ at the top) so it does not use up your weekly hours.

*Powered by Tencent Hunyuan (Hunyuan3D 2.1, Tencent Hunyuan 3D 2.1 Community License: not for use in the EU, UK or South Korea)
and UniRig (VAST-AI-Research, MIT). Tencent is not affiliated with and does not endorse this tool.*""")

code(f"""# 1. Settings, GPU check, get the code
RIG = True   # bones (UniRig) add about 5 minutes to the install; set to False to skip
import subprocess, os, time, shutil
gpus = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()
if not gpus:
    raise SystemExit('❌ No GPU. Session options ▸ Accelerator ▸ GPU T4 x2, then Run All again.')
print('GPUs:', gpus)
try:
    subprocess.run(['git', 'ls-remote', '{REPO}'], check=True, capture_output=True, timeout=30)
except Exception:
    raise SystemExit('❌ No internet. Session options ▸ Internet ▸ on (needs a phone-verified account), then Run All again.')
total, used, free = shutil.disk_usage('/')
print(f'Disk: {{free / 1e9:.0f}} GB free')
os.makedirs('/content', exist_ok=True)   # the install scripts use /content, like on Colab
if os.path.isdir('/content/ai-3d-maker'):
    subprocess.run('cd /content/ai-3d-maker && git pull -q', shell=True)
else:
    subprocess.run('git clone -q --depth 1 {REPO} /content/ai-3d-maker', shell=True, check=True)

def run_script(name):
    # runs an install script, shows each step, and on error the end of its output
    t0 = time.time(); tail = []; t = t0
    p = subprocess.Popen(['bash', '/content/ai-3d-maker/colab/' + name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = open('/content/install.log', 'a')
    for line in p.stdout:
        log.write(line); tail = (tail + [line.rstrip()])[-40:]
        if line.startswith('STEP '):
            if t != t0: print(f'  ({{time.time() - t:.0f}} s)', flush=True)
            print('▶', line[5:].strip(), end='', flush=True); t = time.time()
    p.wait()
    if p.returncode:
        print('  FAILED\\n' + '\\n'.join(tail)); raise SystemExit(f'❌ {{name}} failed (full log: /content/install.log)')
    print(f'  ({{time.time() - t:.0f}} s)\\n✅ done in {{(time.time() - t0) / 60:.1f}} min')""")

code("""# 2. Install Hunyuan3D 2.1 (about 10 minutes)
run_script('install_hunyuan.sh')""")

code("""# 3. Install UniRig for bones (about 6 minutes; skipped if RIG is False)
if RIG:
    run_script('install_unirig.sh')
else:
    print('Bones skipped (RIG is False)')""")

code(f"""# 4. Start one server per GPU and get your link
import subprocess, time, re, secrets, urllib.request, os, json
from IPython.display import HTML, display
subprocess.run('cd /content/ai-3d-maker && git pull -q', shell=True)
KEY = secrets.token_urlsafe(9)
subprocess.run('pkill -f ai-3d-maker/server/server.py; pkill -f cloudflared', shell=True)
if not os.path.exists('/content/cloudflared'):
    subprocess.run('wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared', shell=True)
N = min(2, len(gpus))
servers = []
for i in range(N):
    port = 8000 + i
    env = dict(os.environ, ACCESS_KEY=KEY, PORT=str(port), CUDA_VISIBLE_DEVICES=str(i),
               WORK_DIR=f'/content/jobs{{i}}', SERVER_LABEL=f'Kaggle GPU {{i + 1}}')
    srv = subprocess.Popen(['/content/venv_hy/bin/python', '/content/ai-3d-maker/server/server.py'], env=env,
                           stdout=open(f'/content/server{{i}}.log', 'w'), stderr=subprocess.STDOUT)
    subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{{port}}'],
                     stdout=open(f'/content/tunnel{{i}}.log', 'w'), stderr=subprocess.STDOUT)
    servers.append({{'i': i, 'port': port, 'proc': srv, 'url': None}})
for s in servers:
    for _ in range(90):
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open(f"/content/tunnel{{s['i']}}.log").read())
        if m: s['url'] = m.group(0); break
        time.sleep(1)
for s in servers:
    ok = False
    for _ in range(120):
        if s['proc'].poll() is not None: break
        try:
            s['h'] = json.load(urllib.request.urlopen(f"http://127.0.0.1:{{s['port']}}/health", timeout=5)); ok = True; break
        except Exception: time.sleep(2)
    if not ok or not s['url']:
        print(open(f"/content/server{{s['i']}}.log").read()[-3000:]); raise SystemExit(f"❌ Server {{s['i'] + 1}} did not start (log above).")
    for _ in range(30):
        try: urllib.request.urlopen(s['url'] + '/health', timeout=5); break
        except Exception: time.sleep(2)
LINK = SITE_URL = '{SITE}?' + '&'.join(f"server={{s['url']}}&key={{KEY}}" for s in servers)
for s in servers:
    print(f"GPU {{s['i'] + 1}}: {{s['h']['gpu']}} | bones: {{s['h']['rig']}} | {{s['url']}}")
print('Key:', KEY)
display(HTML(f'<p style="font-size:18px">✅ Ready ({{N}} GPU{{"s" if N > 1 else ""}}). <a href="{{LINK}}" target="_blank"><b>Open AI 3D Maker</b></a><br>'
             f'<span style="font-size:13px">Keep this tab open. If the page already has Colab connected, Kaggle is added next to it. '
             f'The link changes each time you start the notebook.</span></p>'))""")

code("""# 5. (If something goes wrong) show the server logs
for i in range(2):
    if os.path.exists(f'/content/server{i}.log'):
        print(f'===== GPU {i + 1} =====\\n' + open(f'/content/server{i}.log').read()[-4000:])""")

nb = {"cells": cells, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                   "dataSources": [], "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai_3d_maker_kaggle.ipynb')
json.dump(nb, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(out)
