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

code(f"""#@title 1. Settings, GPU check, get the code
RIG = True  #@param {{type:"boolean"}}
#@markdown ☝️ Bones (UniRig) add about 5 minutes to the install.
import subprocess, os, time
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
if not gpu:
    raise SystemExit('❌ No GPU. Runtime ▸ Change runtime type ▸ T4 GPU, then Runtime ▸ Run all.')
print('GPU:', gpu)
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

code("""#@title 2. Install Hunyuan3D 2.1 (about 10 minutes)
run_script('install_hunyuan.sh')""")

code("""#@title 3. Install UniRig for bones (about 6 minutes; skipped if RIG is off)
if RIG:
    run_script('install_unirig.sh')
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
