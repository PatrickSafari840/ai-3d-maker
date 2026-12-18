# server.py: the AI 3D Maker job server. Runs on Google Colab or Kaggle (free T4 GPUs), started by the notebook.
# On Kaggle (2 x T4) the notebook starts one server per GPU (CUDA_VISIBLE_DEVICES, own PORT and WORK_DIR).
# A job: picture -> Hunyuan3D 2.1 shape -> (PBR texture) -> (UniRig bones), or: your own model -> (texture) -> (bones).
# The web page (GitHub Pages) talks to it through a cloudflared tunnel: POST /jobs, GET /jobs/<id>, GET /files/<id>/<name>.
# Only one big model is in GPU memory at a time (the T4 has 15 GB: shape needs ~10 GB, texture more), so they are swapped.
# Runs inside the Hunyuan venv (Python 3.10). UniRig runs as a separate program in its own venv (Python 3.11).
import os, sys, json, time, uuid, threading, queue, traceback, subprocess, shutil, gc, zipfile, random, logging
os.environ["MPLBACKEND"] = "Agg"   # Colab sets an inline notebook backend that does not work outside the notebook

HY = os.environ.get('HY_DIR', '/content/Hunyuan3D-2.1')
UNIRIG = os.environ.get('UNIRIG_DIR', '/content/UniRig')
UNIRIG_VENV = os.environ.get('UNIRIG_VENV', '/content/venv_ur')
WORK = os.environ.get('WORK_DIR', '/content/jobs')
KEY = os.environ.get('ACCESS_KEY', '')
PORT = int(os.environ.get('PORT', '8000'))
LABEL = os.environ.get('SERVER_LABEL', 'Colab')   # shown on the page when several GPUs are connected (Colab, Kaggle GPU 1, ...)
os.makedirs(WORK, exist_ok=True)
os.chdir(HY)
sys.path.insert(0, os.path.join(HY, 'hy3dshape'))
sys.path.insert(0, os.path.join(HY, 'hy3dpaint'))
try:
    from utils.torchvision_fix import apply_fix   # hy3dpaint/utils (needed by RealESRGAN on new torchvision)
    apply_fix()
except Exception as e:
    print('torchvision fix skipped:', e)

import torch, trimesh
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, Response

HAS_RIG = os.path.exists(os.path.join(UNIRIG_VENV, 'bin', 'python')) and os.path.isdir(UNIRIG)
if HAS_RIG:
    # UniRig writes its temporary files into tmp/ inside the folder it runs from. With several servers on one machine
    # (Kaggle: one per GPU) they would overwrite each other, so each server runs UniRig from its own folder:
    # a tree of links to the same files (nothing is copied).
    own = os.path.join(WORK, '_unirig')
    subprocess.run(['rm', '-rf', own]); subprocess.run(['cp', '-rs', os.path.abspath(UNIRIG), own], check=True)
    UNIRIG = own
QUALITY = {  # steps, octree resolution
    'draft': (20, 256),
    'normal': (30, 320),
    'high': (50, 384),
}
TEXTURE = {  # views, view resolution, texture size (T4-safe first)
    'fast': (6, 512, 2048),
    'normal': (6, 512, 4096),
    'high': (8, 768, 4096),   # may run out of memory on a T4
}

# ---------- models (one big model in the GPU at a time) ----------
MODEL = {'name': None, 'obj': None}
RMBG = None

def unload():
    if MODEL['obj'] is not None:
        MODEL['obj'] = None
        MODEL['name'] = None
    gc.collect()
    torch.cuda.empty_cache()
    try:   # give freed RAM back to the system (free Colab has only 12.7 GB)
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass

def low_ram_dino():
    # The texture model's DINOv2-giant helper loads in float32 on the CPU (4.4 GB) and is then copied to float16:
    # too much RAM for free Colab. Load it in float16 straight away instead.
    from hunyuanpaintpbr.unet import modules
    from transformers import AutoImageProcessor, AutoModel
    def init(self, path):
        torch.nn.Module.__init__(self)
        self.dino_processor = AutoImageProcessor.from_pretrained(path)
        self.dino_v2 = AutoModel.from_pretrained(path, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        for p in self.parameters():
            p.requires_grad = False
        self.dino_v2.eval()
    modules.Dino_v2.__init__ = init

def ram_gb():
    # (free RAM, RAM used by this server) in GB
    try:
        info = dict(l.split(':', 1) for l in open('/proc/meminfo'))
        free = int(info['MemAvailable'].split()[0]) / 1e6
        rss = int([l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1]) / 1e6
        return round(free, 1), round(rss, 1)
    except Exception:
        return None, None

def low_ram_unet():
    # The texture UNet is normally built in float32 on the CPU, copied once more (its 'dual' reference copy) and its
    # 3.9 GB weight file is read whole into RAM: more than the 12.7 GB of free Colab. Here it is built in float16
    # straight on the GPU and the weight file is memory-mapped.
    import diffusers.pipelines.pipeline_loading_utils as plu
    from diffusers.utils import dynamic_modules_utils as dmu
    orig = dmu.get_class_from_dynamic_module
    if getattr(orig, '_low_ram', False):
        return
    def wrapped(*a, **k):
        cls = orig(*a, **k)
        if getattr(cls, '__name__', '') == 'UNet2p5DConditionModel' and not getattr(cls, '_low_ram', False):
            def from_pretrained(path, **kwargs):
                from diffusers.models import UNet2DConditionModel
                dtype = kwargs.pop('torch_dtype', torch.float32)
                config = json.load(open(os.path.join(path, 'config.json'), encoding='utf-8'))
                ckpt_path = os.path.join(path, 'diffusion_pytorch_model.bin')
                try:
                    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True, mmap=True)
                except Exception:
                    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                old = torch.get_default_dtype()
                torch.set_default_dtype(dtype)
                try:
                    with torch.device('cuda'):
                        unet = UNet2DConditionModel(**config)
                        model = cls(unet)
                        c = unet.conv_in
                        model.unet.conv_in = torch.nn.Conv2d(12, c.out_channels, kernel_size=c.kernel_size, stride=c.stride,
                                                             padding=c.padding, dilation=c.dilation, groups=c.groups,
                                                             bias=c.bias is not None)
                finally:
                    torch.set_default_dtype(old)
                model.load_state_dict(ckpt, strict=True)
                del ckpt
                gc.collect()
                return model.to(dtype)
            cls.from_pretrained = staticmethod(from_pretrained)
            cls._low_ram = True
        return cls
    wrapped._low_ram = True
    for mod in list(sys.modules.values()):
        if getattr(mod, 'get_class_from_dynamic_module', None) is orig:
            mod.get_class_from_dynamic_module = wrapped
    plu.get_class_from_dynamic_module = wrapped

def get_shape():
    # Low-memory loader: free Colab has 12.7 GB of RAM, and the normal loader builds the 3.3B model in float32 on the
    # CPU (13 GB) before copying the weights. Here the model is built in float16 directly on the GPU, and the
    # checkpoint is memory-mapped instead of read into RAM.
    if MODEL['name'] != 'shape':
        unload()
        import yaml
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config
        from hy3dshape.utils import smart_load_model
        cfg_path, ckpt_path = smart_load_model('tencent/Hunyuan3D-2.1', subfolder='hunyuan3d-dit-v2-1',
                                               use_safetensors=False, variant='fp16')
        config = yaml.safe_load(open(cfg_path))
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True, mmap=True)
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            with torch.device('cuda'):
                model = instantiate_from_config(config['model'])
                model.load_state_dict(ckpt['model'])
                vae = instantiate_from_config(config['vae'])
                vae.load_state_dict(ckpt['vae'], strict=False)
                conditioner = instantiate_from_config(config['conditioner'])
                if 'conditioner' in ckpt:
                    conditioner.load_state_dict(ckpt['conditioner'])
                image_processor = instantiate_from_config(config['image_processor'])
                scheduler = instantiate_from_config(config['scheduler'])
        finally:
            torch.set_default_dtype(old)
        del ckpt
        gc.collect()
        MODEL['obj'] = Hunyuan3DDiTFlowMatchingPipeline(vae=vae, model=model, scheduler=scheduler, conditioner=conditioner,
                                                        image_processor=image_processor, device='cuda', dtype=torch.float16)
        MODEL['name'] = 'shape'
    return MODEL['obj']

def get_paint(level):
    views, res, tex = TEXTURE[level]
    name = f'paint-{level}'
    if MODEL['name'] != name:
        unload()
        low_ram_dino()
        low_ram_unet()
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        conf = Hunyuan3DPaintConfig(max_num_view=views, resolution=res)
        conf.realesrgan_ckpt_path = os.path.join(HY, 'hy3dpaint/ckpt/RealESRGAN_x4plus.pth')
        conf.multiview_cfg_path = os.path.join(HY, 'hy3dpaint/cfgs/hunyuan-paint-pbr.yaml')
        conf.custom_pipeline = os.path.join(HY, 'hy3dpaint/hunyuanpaintpbr')
        conf.texture_size = tex
        conf.render_size = min(2048, tex)
        MODEL['obj'] = Hunyuan3DPaintPipeline(conf)
        MODEL['name'] = name
    return MODEL['obj']

def remove_bg(img):
    global RMBG
    if RMBG is None:
        from hy3dshape.rembg import BackgroundRemover
        RMBG = BackgroundRemover()
    return RMBG(img.convert('RGB'))

# ---------- jobs ----------
JOBS = {}
QUEUE = queue.Queue()
LOCK = threading.Lock()

def public(j):
    keys = ('id', 'status', 'stage', 'progress', 'files', 'error', 'warning', 'created', 'started', 'finished', 'opt', 'name', 'log', 'times')
    return {k: j.get(k) for k in keys}

def save(j):
    with open(os.path.join(WORK, j['id'], 'job.json'), 'w') as f:
        json.dump(public(j), f)

def stage(j, text, progress):
    j['stage'] = text
    j['progress'] = progress
    j['times'][text] = time.time()
    j['log'].append(time.strftime('%H:%M:%S ') + text)
    print(f"[{j['id']}] {text}  (RAM free / server: {ram_gb()} GB)", flush=True)
    save(j)

def add_file(j, label, name):
    if os.path.exists(os.path.join(WORK, j['id'], name)):
        j['files'][label] = name
        save(j)

def run(cmd, j, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, shell=True, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip().splitlines()
    j['log'] += ['  ' + l for l in out[-15:]]
    if p.returncode != 0:
        raise RuntimeError(f'command failed ({p.returncode}): {cmd}\n' + '\n'.join(out[-30:]))
    return out

def load_mesh(path):
    m = trimesh.load(path, force='mesh')
    return m

def do_job(j):
    d = os.path.join(WORK, j['id'])
    o = j['opt']
    seed = int(o.get('seed') or 0) or random.randint(1, 2**31 - 1)
    o['seed'] = seed
    picture = None
    pic_path = os.path.join(d, 'input.png')
    if os.path.exists(pic_path):
        picture = Image.open(pic_path)
        if o.get('remove_bg', True) or picture.mode != 'RGBA':
            stage(j, 'Removing the background', 3)
            picture = remove_bg(picture)
        picture.save(os.path.join(d, 'input_clean.png'))
        add_file(j, 'picture', 'input_clean.png')

    # 1. shape
    model_in = j.get('model_in')
    if model_in:
        stage(j, 'Reading your model', 8)
        mesh = load_mesh(os.path.join(d, model_in))
        mesh.export(os.path.join(d, 'shape.glb'))
        mesh.export(os.path.join(d, 'shape.obj'))
        if model_in.endswith(('.glb', '.fbx')):
            j['rig_src'] = model_in   # bones go on the original file, so its texture and materials are kept
    else:
        if picture is None:
            raise RuntimeError('no picture')
        stage(j, 'Loading the shape model', 6)
        pipe = get_shape()
        steps, octree = QUALITY.get(o.get('quality', 'normal'), QUALITY['normal'])
        stage(j, f'Making the shape ({steps} steps)', 12)
        from hy3dshape.pipelines import export_to_trimesh
        from hy3dshape.postprocessors import FaceReducer, FloaterRemover, DegenerateFaceRemover
        out = pipe(image=picture, num_inference_steps=steps, guidance_scale=float(o.get('guidance', 5.0)),
                   generator=torch.Generator().manual_seed(seed), octree_resolution=octree,
                   num_chunks=8000, output_type='mesh')
        mesh = export_to_trimesh(out)[0]
        del pipe, out   # so unload() really frees the shape model before the texture model loads
        stage(j, 'Cleaning the shape', 35)
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=int(o.get('faces', 40000)))
        for ext in ('glb', 'obj', 'stl'):
            mesh.export(os.path.join(d, 'shape.' + ext))
    j['stats'] = {'faces': int(len(mesh.faces)), 'vertices': int(len(mesh.vertices))}
    add_file(j, 'shape', 'shape.glb')
    add_file(j, 'shape_obj', 'shape.obj')
    add_file(j, 'shape_stl', 'shape.stl')
    last = j.get('rig_src') or 'shape.glb'

    # 2. texture (PBR: colour + metal + roughness)
    if o.get('texture') and picture is not None:
        level = o.get('texture_level', 'fast')
        stage(j, 'Loading the texture model', 40)
        paint = get_paint(level)
        stage(j, 'Painting the texture', 45)
        out_obj = paint(mesh_path=os.path.join(d, 'shape.obj'), image_path=picture,
                        output_mesh_path=os.path.join(d, 'textured.obj'), use_remesh=True, save_glb=False)
        del paint   # or unload() cannot free the texture model and UniRig runs out of GPU memory
        stage(j, 'Packing the textured model', 70)
        from convert_utils import create_glb_with_pbr_materials
        tex = {'albedo': out_obj.replace('.obj', '.jpg'),
               'metallic': out_obj.replace('.obj', '_metallic.jpg'),
               'roughness': out_obj.replace('.obj', '_roughness.jpg')}
        here = os.getcwd()
        os.chdir(d)   # it writes mr_combined.png into the current folder
        try:
            create_glb_with_pbr_materials(out_obj, tex, os.path.join(d, 'textured.glb'))
        finally:
            os.chdir(here)
        add_file(j, 'textured', 'textured.glb')
        last = 'textured.glb'

    # 3. bones (UniRig: skeleton -> skin weights -> merge onto the model)
    if o.get('rig'):
        if not HAS_RIG:
            raise RuntimeError('UniRig is not installed on this Colab (set RIG = True in the notebook and run it again)')
        unload()   # give UniRig the whole GPU
        env = dict(os.environ)
        env['PATH'] = os.path.join(UNIRIG_VENV, 'bin') + ':' + env['PATH']
        env['VIRTUAL_ENV'] = UNIRIG_VENV
        env.pop('PYTHONPATH', None)
        src = os.path.join(d, last)
        rseed = int(o.get('rig_seed') or 12345)
        stage(j, 'Finding the bones', 75)
        try:
            def need(name, what):
                # UniRig's scripts end with exit code 0 even when Python failed: check the file is really there
                if not os.path.exists(os.path.join(d, name)):
                    tail = [l.strip() for l in j['log'][-40:] if 'rror' in l or 'out of memory' in l]
                    raise RuntimeError(what + ' failed' + (': ' + tail[-1][:300] if tail else ''))
            run(f'bash launch/inference/generate_skeleton.sh --input "{src}" --output "{d}/skeleton.fbx" --seed {rseed}', j, UNIRIG, env)
            need('skeleton.fbx', 'Finding the bones')
            stage(j, 'Weighting the skin', 85)
            run(f'bash launch/inference/generate_skin.sh --input "{d}/skeleton.fbx" --output "{d}/skin.fbx"', j, UNIRIG, env)
            need('skin.fbx', 'Weighting the skin')
            stage(j, 'Putting the bones in the model', 93)
            run(f'bash launch/inference/merge.sh --source "{d}/skin.fbx" --target "{src}" --output "{d}/rigged.glb"', j, UNIRIG, env)
            need('rigged.glb', 'Putting the bones in the model')
            add_file(j, 'rigged', 'rigged.glb')
            try:
                run(f'bash launch/inference/merge.sh --source "{d}/skin.fbx" --target "{src}" --output "{d}/rigged.fbx"', j, UNIRIG, env)
                add_file(j, 'rigged_fbx', 'rigged.fbx')
            except Exception as e:
                j['log'].append('FBX copy skipped: ' + str(e)[:200])
        except Exception as e:
            # keep the shape and texture: the job still finishes, with a warning
            traceback.print_exc()
            j['warning'] = 'Bones failed: ' + str(e).splitlines()[0][:300]
            j['log'].append(j['warning'])

    stage(j, 'Zipping the files', 98)
    with zipfile.ZipFile(os.path.join(d, 'all_files.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(d)):
            if name.endswith(('.glb', '.obj', '.mtl', '.stl', '.fbx', '.jpg', '.png')) and not name.startswith('white_mesh'):
                z.write(os.path.join(d, name), name)
    add_file(j, 'zip', 'all_files.zip')

def worker():
    while True:
        jid = QUEUE.get()
        j = JOBS.get(jid)
        if not j or j['status'] == 'cancelled':
            continue
        j['status'] = 'running'
        j['started'] = time.time()
        try:
            do_job(j)
            j['status'] = 'done'
            j['stage'] = 'Done'
            j['progress'] = 100
        except torch.cuda.OutOfMemoryError:
            traceback.print_exc()
            unload()
            j['status'] = 'error'
            j['error'] = 'The GPU ran out of memory. Try texture quality "fast", fewer faces, or quality "draft".'
        except Exception as e:
            traceback.print_exc()
            j['status'] = 'error'
            j['error'] = str(e)[-1500:]
        j['finished'] = time.time()
        save(j)

def load_old_jobs():
    for jid in os.listdir(WORK):
        p = os.path.join(WORK, jid, 'job.json')
        if os.path.exists(p):
            try:
                j = json.load(open(p))
                if j['status'] in ('queued', 'running'):
                    j['status'] = 'error'
                    j['error'] = 'The server restarted during this job.'
                j.setdefault('times', {})
                JOBS[jid] = j
            except Exception:
                pass

# ---------- web API ----------
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 90 * 1024 * 1024
logging.getLogger('werkzeug').setLevel(logging.ERROR)

@app.after_request
def cors(r):
    r.headers['Access-Control-Allow-Origin'] = '*'
    r.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-Key'
    r.headers['Access-Control-Allow-Methods'] = 'GET, POST, DELETE, OPTIONS'
    return r

@app.before_request
def check_key():
    if request.method == 'OPTIONS':
        return Response(status=204)
    if KEY and request.path != '/health':
        if (request.headers.get('X-Key') or request.args.get('key')) != KEY:
            return jsonify(error='wrong key'), 403

@app.route('/')
def home():
    return jsonify(ok=True, app='AI 3D Maker server', see='/health')

@app.route('/health')
def health():
    free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    ram_free, ram_used = ram_gb()
    return jsonify(ok=True, ram_free_gb=ram_free, ram_used_gb=ram_used, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
                   gpu_free_gb=round(free / 1e9, 1), gpu_total_gb=round(total / 1e9, 1),
                   rig=HAS_RIG, loaded=MODEL['name'], queue=QUEUE.qsize(),
                   running=sum(1 for j in JOBS.values() if j['status'] == 'running'),
                   needs_key=bool(KEY), label=LABEL)

@app.route('/jobs', methods=['GET'])
def list_jobs():
    js = sorted(JOBS.values(), key=lambda j: j['created'], reverse=True)
    return jsonify([public(j) for j in js])

@app.route('/jobs', methods=['POST'])
def new_job():
    jid = time.strftime('%m%d-%H%M%S-') + uuid.uuid4().hex[:4]
    d = os.path.join(WORK, jid)
    os.makedirs(d)
    try:
        opt = json.loads(request.form.get('options') or '{}')
    except Exception:
        opt = {}
    pic = request.files.get('image')
    model = request.files.get('model')
    if not pic and not model:
        shutil.rmtree(d)
        return jsonify(error='send a picture or a model'), 400
    if pic:
        Image.open(pic.stream).save(os.path.join(d, 'input.png'))
    model_in = None
    if model:
        ext = os.path.splitext(model.filename or '')[1].lower()
        if ext not in ('.glb', '.gltf', '.obj', '.fbx', '.ply', '.stl'):
            shutil.rmtree(d)
            return jsonify(error='model must be .glb, .obj, .fbx, .ply or .stl'), 400
        model_in = 'model_in' + ext
        model.save(os.path.join(d, model_in))
    name = (request.form.get('name') or (pic.filename if pic else model.filename) or 'model')[:60]
    j = {'id': jid, 'status': 'queued', 'stage': 'Waiting in line', 'progress': 0, 'files': {}, 'error': None,
         'created': time.time(), 'started': None, 'finished': None, 'opt': opt, 'name': name, 'log': [], 'times': {},
         'model_in': model_in}
    JOBS[jid] = j
    save(j)
    QUEUE.put(jid)
    return jsonify(public(j))

@app.route('/jobs/<jid>', methods=['GET'])
def get_job(jid):
    j = JOBS.get(jid)
    if not j:
        return jsonify(error='no such job'), 404
    r = public(j)
    r['position'] = list(QUEUE.queue).index(jid) + 1 if jid in QUEUE.queue else 0
    r['stats'] = j.get('stats')
    return jsonify(r)

@app.route('/jobs/<jid>', methods=['DELETE'])
def delete_job(jid):
    j = JOBS.get(jid)
    if not j:
        return jsonify(error='no such job'), 404
    if j['status'] == 'running':
        return jsonify(error='this job is running; wait for it to finish'), 409
    j['status'] = 'cancelled'
    JOBS.pop(jid, None)
    shutil.rmtree(os.path.join(WORK, jid), ignore_errors=True)
    return jsonify(ok=True)

@app.route('/files/<jid>/<path:name>')
def files(jid, name):
    return send_from_directory(os.path.join(WORK, jid), name, as_attachment=request.args.get('download') == '1')

if __name__ == '__main__':
    load_old_jobs()
    threading.Thread(target=worker, daemon=True).start()
    print(f'AI 3D Maker server on port {PORT}; GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}; bones: {HAS_RIG}', flush=True)
    app.run(host='127.0.0.1', port=PORT, threaded=True)
