// app.js: AI 3D Maker page. Talks to the Colab server (server/server.py) and shows the models in a three.js viewer.
// Server address + key come from ?server=...&key=... (the Colab link) or the manual box; saved in localStorage.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const REPO = 'PatrickSafari840/ai-3d-maker';
const $ = (id) => document.getElementById(id);
const S = { url: '', key: '', online: false, jobs: [], sel: null, which: 'shape', mode: 'picture', pic: null, model: null, gpu: null };

// ---------- helpers ----------
function toast(t, ms = 3500) { const e = $('toast'); e.textContent = t; e.classList.add('show'); clearTimeout(toast.t); toast.t = setTimeout(() => e.classList.remove('show'), ms); }
function api(path, opt = {}) {
  opt.headers = Object.assign({ 'X-Key': S.key }, opt.headers || {});
  return fetch(S.url + path, opt).then(async (r) => {
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  });
}
const fileUrl = (job, name, dl) => `${S.url}/files/${job.id}/${name}?key=${encodeURIComponent(S.key)}${dl ? '&download=1' : ''}`;
const fmtTime = (s) => s < 60 ? Math.round(s) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s';
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- connect ----------
$('colabLink').href = `https://colab.research.google.com/github/${REPO}/blob/main/colab/ai_3d_maker.ipynb`;
function setConn(state, text) { const c = $('conn'); c.className = 'conn ' + state; $('connText').textContent = text; }
async function connect(url, key, quiet) {
  url = (url || '').trim().replace(/\/+$/, '');
  if (!url) return;
  if (!/^https?:\/\//.test(url)) url = 'https://' + url;
  S.url = url; S.key = (key || '').trim();
  $('srvUrl').value = S.url; $('srvKey').value = S.key;
  setConn('wait', 'Connecting…');
  try {
    const h = await api('/health');
    await api('/jobs');   // checks the key
    S.online = true; S.gpu = h;
    localStorage.setItem('a3m-server', JSON.stringify({ url: S.url, key: S.key }));
    setConn('on', 'Connected · ' + h.gpu.replace('NVIDIA ', ''));
    $('gpuInfo').textContent = `GPU: ${h.gpu} · ${h.gpu_free_gb} of ${h.gpu_total_gb} GB free · bones: ${h.rig ? 'yes' : 'not installed'}`;
    $('optRig').disabled = !h.rig;
    if (!h.rig) $('optRig').checked = false;
    updateMake();
    refreshJobs();
  } catch (e) {
    S.online = false;
    setConn('off', 'Not connected');
    $('gpuInfo').textContent = 'Could not reach the server: ' + e.message + '. Is the Colab notebook still running? The link changes each time it starts.';
    if (!quiet) toast('Could not connect: ' + e.message);
    updateMake();
  }
}
$('btnConnect').onclick = () => connect($('srvUrl').value, $('srvKey').value);
setInterval(async () => {   // keep the status dot honest
  if (!S.url) return;
  try { const h = await api('/health'); if (!S.online) connect(S.url, S.key, true); S.gpu = h; }
  catch { if (S.online) { S.online = false; setConn('off', 'Lost the server'); updateMake(); } }
}, 15000);

// ---------- inputs ----------
document.querySelectorAll('.tab').forEach((b) => b.onclick = () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b));
  S.mode = b.dataset.mode;
  $('modelDrop').classList.toggle('hidden', S.mode !== 'model');
  document.querySelectorAll('.pic-only').forEach((e) => e.classList.toggle('hidden', S.mode === 'model'));
  $('picText').innerHTML = S.mode === 'model'
    ? '🖼️ Optional: a picture to paint the texture from'
    : '🖼️ Drop a picture here, click, or paste (Ctrl+V)<br><small>one object or character, full body, plain background is best</small>';
  if (S.mode === 'model') $('optTex').checked = !!S.pic;
  updateMake();
});
function setupDrop(zone, input, onFile) {
  zone.onclick = () => input.click();
  input.onchange = () => input.files[0] && onFile(input.files[0]);
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add('over'); };
  zone.ondragleave = () => zone.classList.remove('over');
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) onFile(f); };
}
function setPic(f) {
  if (!f.type.startsWith('image/')) return toast('That is not a picture.');
  S.pic = f;
  const img = $('picPreview'); img.src = URL.createObjectURL(f); img.classList.remove('hidden');
  $('picText').classList.add('hidden');
  if (S.mode === 'model') $('optTex').checked = true;
  updateMake();
}
setupDrop($('picDrop'), $('picFile'), setPic);
setupDrop($('modelDrop'), $('modelFile'), (f) => {
  if (!/\.(glb|gltf|obj|fbx|ply|stl)$/i.test(f.name)) return toast('Use a .glb, .obj, .fbx, .ply or .stl file.');
  S.model = f; $('modelName').textContent = f.name + ' · ' + (f.size / 1e6).toFixed(1) + ' MB'; updateMake();
});
document.addEventListener('paste', (e) => {
  const it = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
  if (it) setPic(it.getAsFile());
});
$('btnDice').onclick = () => { $('optSeed').value = 1 + Math.floor(Math.random() * 999999); };
['optTex', 'optRig'].forEach((id) => $(id).onchange = updateMake);
function updateMake() {
  $('optTexLevel').parentElement.classList.toggle('hidden', !$('optTex').checked);
  let ok = S.online, msg = '';
  if (!S.online) msg = 'Start the Colab notebook first (step 1).';
  else if (S.mode === 'picture' && !S.pic) { ok = false; msg = 'Add a picture.'; }
  else if (S.mode === 'model' && !S.model) { ok = false; msg = 'Add a model file.'; }
  else if (S.mode === 'model' && $('optTex').checked && !S.pic) { ok = false; msg = 'A texture needs a picture.'; }
  else if (S.mode === 'model' && !$('optTex').checked && !$('optRig').checked) { ok = false; msg = 'Pick texture and/or bones.'; }
  $('btnMake').disabled = !ok; $('makeMsg').textContent = msg;
}
$('btnMake').onclick = async () => {
  const fd = new FormData();
  const opt = { remove_bg: $('optBg').checked, quality: $('optQuality').value, faces: +$('optFaces').value,
    texture: $('optTex').checked, texture_level: $('optTexLevel').value, rig: $('optRig').checked, seed: +$('optSeed').value || 0 };
  fd.append('options', JSON.stringify(opt));
  if (S.pic) fd.append('image', S.pic, S.pic.name || 'picture.png');
  if (S.mode === 'model') fd.append('model', S.model, S.model.name);
  fd.append('name', (S.mode === 'model' ? S.model.name : (S.pic.name || 'picture')).replace(/\.[^.]+$/, ''));
  $('btnMake').disabled = true; $('makeMsg').textContent = 'Sending…';
  try {
    const j = await api('/jobs', { method: 'POST', body: fd });
    toast('Started! It shows in "Your models".');
    S.sel = j.id; S.which = null;
    await refreshJobs();
  } catch (e) { toast('Could not start: ' + e.message); }
  updateMake();
};

// ---------- jobs ----------
async function refreshJobs() {
  if (!S.online) return;
  try { S.jobs = await api('/jobs'); } catch (e) { return; }
  renderJobs();
  const sel = S.jobs.find((j) => j.id === S.sel);
  if (sel) showJob(sel);
}
$('btnRefresh').onclick = refreshJobs;
setInterval(() => { if (S.jobs.some((j) => j.status === 'queued' || j.status === 'running')) refreshJobs(); }, 4000);
function jobStatus(j) {
  const now = Date.now() / 1000;
  if (j.status === 'done') return `<div class="st ok">✓ Done in ${fmtTime(j.finished - j.started)}</div>` +
    (j.warning ? `<div class="st err">⚠ ${esc(j.warning)}</div>` : '');
  if (j.status === 'error') return `<div class="st err">✗ ${esc(j.error || 'failed')}</div>`;
  if (j.status === 'queued') return `<div class="st">⏳ Waiting in line…</div>`;
  return `<div class="st">${esc(j.stage)} · ${fmtTime(now - j.started)}</div><div class="bar"><i style="width:${j.progress}%"></i></div>`;
}
function renderJobs() {
  const box = $('jobs');
  if (!S.jobs.length) { box.innerHTML = '<p class="muted">Nothing yet.</p>'; return; }
  box.innerHTML = S.jobs.map((j) => `
    <div class="job ${j.id === S.sel ? 'sel' : ''}" data-id="${j.id}">
      ${j.files.picture ? `<img src="${fileUrl(j, j.files.picture)}" alt="">` : '<div class="ph">📦</div>'}
      <div><div class="name">${esc(j.name)}</div>${jobStatus(j)}</div>
      <button class="del" title="Delete">🗑</button>
    </div>`).join('');
  box.querySelectorAll('.job').forEach((el) => {
    el.onclick = (e) => {
      const j = S.jobs.find((x) => x.id === el.dataset.id);
      if (e.target.classList.contains('del')) return delJob(j);
      S.sel = j.id; S.which = null; renderJobs(); showJob(j);
    };
  });
}
async function delJob(j) {
  if (!confirm(`Delete "${j.name}" and its files from the Colab server?`)) return;
  try { await api('/jobs/' + j.id, { method: 'DELETE' }); if (S.sel === j.id) { S.sel = null; clearModel(); } refreshJobs(); }
  catch (e) { toast(e.message); }
}
const LABELS = { shape: 'Shape .glb', shape_obj: '.obj', shape_stl: '.stl (3D print)', textured: 'Textured .glb', rigged: 'With bones .glb', rigged_fbx: 'With bones .fbx', zip: 'All files .zip' };
let shown = '';
function showJob(j) {
  const f = j.files;
  document.querySelectorAll('#which button').forEach((b) => b.disabled = !f[b.dataset.f]);
  if (!S.which || !f[S.which]) S.which = f.rigged ? 'rigged' : f.textured ? 'textured' : f.shape ? 'shape' : null;
  document.querySelectorAll('#which button').forEach((b) => b.classList.toggle('active', b.dataset.f === S.which));
  $('downloads').innerHTML = Object.keys(LABELS).filter((k) => f[k]).map((k) => `<a href="${fileUrl(j, f[k], true)}" download>⬇ ${LABELS[k]}</a>`).join('');
  const st = j.stats ? ` · ${j.stats.faces.toLocaleString()} faces` : '';
  $('vInfo').textContent = `${j.name} · seed ${j.opt.seed || '…'}${st}`;
  const want = S.which ? j.id + '/' + f[S.which] : '';
  if (want && want !== shown) { shown = want; loadModel(fileUrl(j, f[S.which])); }
  if (!want && j.status !== 'done') { $('viewerEmpty').innerHTML = j.status === 'error' ? 'This job failed.' : 'Working on it… the model shows here when the shape is ready.'; }
}
document.querySelectorAll('#which button').forEach((b) => b.onclick = () => {
  if (b.disabled) return; S.which = b.dataset.f;
  const j = S.jobs.find((x) => x.id === S.sel); if (j) showJob(j);
});

// ---------- viewer ----------
const box = $('viewer');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
camera.position.set(1.6, 1.0, 2.2);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(3, 5, 4); scene.add(sun);
const grid = new THREE.GridHelper(4, 20, 0x556070, 0x2a3140); scene.add(grid);
let model = null, helper = null, bones = [], rest = [];
const loader = new GLTFLoader();
function setBg() {
  const v = $('vBg').value;
  scene.background = new THREE.Color(v === 'light' ? 0xe9edf3 : 0x0d1016);
  grid.visible = v === 'grid';
}
$('vBg').onchange = setBg; setBg();
function clearModel(keep) {
  if (model) scene.remove(model); if (helper) scene.remove(helper);
  model = helper = null; bones = []; rest = []; if (!keep) shown = '';
  $('viewerEmpty').classList.remove('hidden');
}
function loadModel(url) {
  let tag = $('viewerLoad'); if (!tag) { tag = document.createElement('div'); tag.id = 'viewerLoad'; box.appendChild(tag); }
  tag.textContent = 'Loading model…'; tag.classList.remove('hidden');
  loader.load(url, (g) => {
    clearModel(true);
    model = g.scene;
    // centre it, standing on the floor, about 1.5 units tall
    const b = new THREE.Box3().setFromObject(model), size = b.getSize(new THREE.Vector3()), c = b.getCenter(new THREE.Vector3());
    const s = 1.5 / Math.max(size.x, size.y, size.z, 1e-6);
    model.scale.setScalar(s);
    model.position.set(-c.x * s, -b.min.y * s, -c.z * s);
    scene.add(model);
    model.traverse((o) => { if (o.isBone) { bones.push(o); rest.push(o.quaternion.clone()); } });
    if (bones.length) {
      helper = new THREE.SkeletonHelper(model); helper.material.depthTest = false; helper.material.linewidth = 2; scene.add(helper);
    }
    applyView();
    controls.target.set(0, 0.75, 0); camera.position.set(1.7, 1.2, 2.4); controls.update();
    $('viewerEmpty').classList.add('hidden'); tag.classList.add('hidden');
    let tris = 0; model.traverse((o) => { if (o.isMesh) tris += (o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count) / 3; });
    $('vInfo').textContent = $('vInfo').textContent.replace(/ · showing.*/, '') + ` · showing ${Math.round(tris).toLocaleString()} triangles${bones.length ? ', ' + bones.length + ' bones' : ''}`;
  }, (p) => { if (p.total) tag.textContent = `Loading model… ${Math.round(p.loaded / p.total * 100)}%`; },
  (e) => { tag.textContent = 'Could not load the model: ' + (e.message || e); });
}
function applyView() {
  if (!model) return;
  model.traverse((o) => { if (o.isMesh) [].concat(o.material).forEach((m) => { m.wireframe = $('vWire').checked; }); });
  if (helper) helper.visible = $('vBones').checked;
}
['vWire', 'vBones'].forEach((id) => $(id).onchange = applyView);
$('vWiggle').onchange = () => { if (!$('vWiggle').checked) bones.forEach((b, i) => b.quaternion.copy(rest[i])); if ($('vWiggle').checked && !bones.length) toast('This model has no bones. Pick "With bones".'); };
function resize() { const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(box); resize();
const clock = new THREE.Clock(), q = new THREE.Quaternion(), ax = new THREE.Vector3();
renderer.setAnimationLoop(() => {
  const t = clock.getElapsedTime();
  if (model && $('vSpin').checked) model.rotation.y += 0.006;
  if ($('vWiggle').checked && bones.length) {
    bones.forEach((b, i) => {
      if (!b.parent || !b.parent.isBone) return;   // keep the root still
      ax.set(Math.sin(i * 1.7), Math.cos(i * 2.3), Math.sin(i * 0.9)).normalize();
      q.setFromAxisAngle(ax, Math.sin(t * 2.2 + i * 0.6) * 0.35);
      b.quaternion.copy(rest[i]).multiply(q);
    });
  }
  controls.update(); renderer.render(scene, camera);
});

// ---------- start ----------
(function init() {
  const p = new URLSearchParams(location.search);
  if (p.get('server')) {
    connect(p.get('server'), p.get('key') || '');
    history.replaceState(null, '', location.pathname);   // don't leave the key in the address bar
  } else {
    try { const s = JSON.parse(localStorage.getItem('a3m-server') || 'null'); if (s) connect(s.url, s.key, true); } catch {}
  }
  updateMake();
})();
