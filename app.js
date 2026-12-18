// app.js: AI 3D Maker page. Talks to one or more GPU servers (server/server.py on Colab and/or Kaggle)
// and shows the models in a three.js viewer. Servers come from ?server=...&key=... (repeatable: the Kaggle link
// has one per GPU) or the manual box, and are saved in localStorage. The batch shares many pictures between all
// connected servers and saves each finished model into a folder on this computer (File System Access API).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const REPO = 'PatrickSafari840/ai-3d-maker';
const $ = (id) => document.getElementById(id);
const S = { servers: [], jobs: [], sel: null, which: 'shape', mode: 'picture', pic: null, model: null };

// ---------- helpers ----------
function toast(t, ms = 3500) { const e = $('toast'); e.textContent = t; e.classList.add('show'); clearTimeout(toast.t); toast.t = setTimeout(() => e.classList.remove('show'), ms); }
function api(srv, path, opt = {}) {
  opt.headers = Object.assign({ 'X-Key': srv.key }, opt.headers || {});
  return fetch(srv.url + path, opt).then(async (r) => {
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  });
}
const fileUrl = (job, name, dl) => `${job._srv.url}/files/${job.id}/${name}?key=${encodeURIComponent(job._srv.key)}${dl ? '&download=1' : ''}`;
const fmtTime = (s) => s < 60 ? Math.round(s) + ' s' : s < 3600 ? Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s' : Math.floor(s / 3600) + ' h ' + Math.round(s % 3600 / 60) + ' min';
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const online = () => S.servers.filter((s) => s.online);
const label = (srv) => srv.h?.label || srv.label || 'GPU';

// ---------- servers ----------
$('colabLink').href = `https://colab.research.google.com/github/${REPO}/blob/main/colab/ai_3d_maker.ipynb`;
$('kaggleLink').href = `https://www.kaggle.com/kernels/welcome?src=https://github.com/${REPO}/blob/main/kaggle/ai_3d_maker_kaggle.ipynb`;
function saveServers() { localStorage.setItem('a3m-servers', JSON.stringify(S.servers.map(({ url, key, label }) => ({ url, key, label })))); }
function setConn() {
  const n = online().length, c = $('conn');
  c.className = 'conn ' + (n ? 'on' : S.servers.length ? 'wait' : 'off');
  $('connText').textContent = n ? `${n} GPU${n > 1 ? 's' : ''} connected` : S.servers.length ? 'GPUs offline' : 'Not connected';
}
function renderServers() {
  $('servers').innerHTML = S.servers.map((s, i) => {
    const h = s.h, busy = h ? h.running + h.queue : 0;
    const info = s.online ? `${h.gpu.replace('NVIDIA ', '')} · ${busy ? busy + ' job' + (busy > 1 ? 's' : '') : 'free'}${h.rig ? '' : ' · no bones'}`
      : s.state === 'wait' ? 'connecting…' : 'not reachable (stopped? the link changes each start)';
    return `<div class="srv ${s.online ? 'on' : s.state === 'wait' ? 'wait' : ''}"><span class="dot"></span>
      <div><b>${esc(label(s))}</b><small>${esc(info)}</small></div><button data-i="${i}" title="Remove">✕</button></div>`;
  }).join('');
  $('servers').querySelectorAll('button').forEach((b) => b.onclick = () => removeServer(S.servers[+b.dataset.i]));
  setConn(); updateMake(); updateBatchButtons();
}
function removeServer(srv) {
  S.servers = S.servers.filter((s) => s !== srv);
  S.jobs = S.jobs.filter((j) => j._srv !== srv);
  saveServers(); renderServers(); renderJobs();
  batchServerGone(srv);
}
async function check(srv) {
  try {
    const h = await api(srv, '/health');
    if (!srv.online) await api(srv, '/jobs');   // checks the key once
    const was = srv.online;
    srv.h = h; srv.online = true; srv.state = 'on'; srv.lostAt = 0;
    if (h.label && h.label !== srv.label) { srv.label = h.label; saveServers(); }
    if (!was) refreshJobs();
  } catch (e) {
    if (srv.online || srv.state === 'wait') srv.lostAt = srv.lostAt || Date.now();
    srv.online = false; srv.state = 'off'; srv.err = e.message;
  }
}
async function addServer(url, key, quiet) {
  url = (url || '').trim().replace(/\/+$/, '');
  if (!url) return;
  if (!/^https?:\/\//.test(url)) url = 'https://' + url;
  let srv = S.servers.find((s) => s.url === url);
  if (!srv) { srv = { url, key: (key || '').trim(), online: false, state: 'wait', lostAt: 0 }; S.servers.push(srv); }
  else srv.key = (key || srv.key).trim();
  renderServers();
  await check(srv);
  if (srv.online) {
    // a new start of the same notebook (same label, new address) replaces the old entry
    S.servers.filter((s) => s !== srv && s.label === srv.label && !s.online).forEach(removeServer);
    if (!quiet) toast(`${label(srv)} connected · ${srv.h.gpu.replace('NVIDIA ', '')}`);
  } else if (!quiet) toast('Could not connect: ' + srv.err);
  saveServers(); renderServers();
}
$('btnConnect').onclick = () => { addServer($('srvUrl').value, $('srvKey').value); $('srvUrl').value = $('srvKey').value = ''; };
setInterval(async () => { await Promise.all(S.servers.map(check)); renderServers(); }, 15000);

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
function readOpts() {
  return { remove_bg: $('optBg').checked, quality: $('optQuality').value, faces: +$('optFaces').value,
    texture: $('optTex').checked, texture_level: $('optTexLevel').value, rig: $('optRig').checked, seed: +$('optSeed').value || 0 };
}
// the server that will get a single job: online, able to do bones if asked, with the shortest line
function pickServer(needRig) {
  const c = online().filter((s) => !needRig || s.h.rig);
  c.sort((a, b) => (a.h.running + a.h.queue + (a.batchBusy ? 1 : 0)) - (b.h.running + b.h.queue + (b.batchBusy ? 1 : 0)));
  return c[0];
}
function updateMake() {
  const n = online().length, anyRig = online().some((s) => s.h.rig);
  $('optTexLevel').parentElement.classList.toggle('hidden', !$('optTex').checked);
  $('optRig').disabled = n > 0 && !anyRig;
  if (n && !anyRig) $('optRig').checked = false;
  let ok = n > 0, msg = '';
  if (!n) msg = 'Start a Colab or Kaggle notebook first (step 1).';
  else if (S.mode === 'picture' && !S.pic) { ok = false; msg = 'Add a picture.'; }
  else if (S.mode === 'model' && !S.model) { ok = false; msg = 'Add a model file.'; }
  else if (S.mode === 'model' && $('optTex').checked && !S.pic) { ok = false; msg = 'A texture needs a picture.'; }
  else if (S.mode === 'model' && !$('optTex').checked && !$('optRig').checked) { ok = false; msg = 'Pick texture and/or bones.'; }
  $('btnMake').disabled = !ok; $('makeMsg').textContent = msg;
}
$('btnMake').onclick = async () => {
  const opt = readOpts(), srv = pickServer(opt.rig);
  if (!srv) return toast('No connected GPU can do that.');
  const fd = new FormData();
  fd.append('options', JSON.stringify(opt));
  if (S.pic) fd.append('image', S.pic, S.pic.name || 'picture.png');
  if (S.mode === 'model') fd.append('model', S.model, S.model.name);
  fd.append('name', (S.mode === 'model' ? S.model.name : (S.pic.name || 'picture')).replace(/\.[^.]+$/, ''));
  $('btnMake').disabled = true; $('makeMsg').textContent = 'Sending…';
  try {
    const j = await api(srv, '/jobs', { method: 'POST', body: fd });
    toast(`Started on ${label(srv)}! It shows in "Your models".`);
    S.sel = srv.url + '|' + j.id; S.which = null;
    await refreshJobs();
  } catch (e) { toast('Could not start: ' + e.message); }
  updateMake();
};

// ---------- jobs (from every server) ----------
const jkey = (j) => j._srv.url + '|' + j.id;
async function refreshJobs() {
  const lists = await Promise.all(online().map(async (srv) => {
    try { return (await api(srv, '/jobs')).map((j) => Object.assign(j, { _srv: srv })); }
    catch { return S.jobs.filter((j) => j._srv === srv); }
  }));
  S.jobs = lists.flat().sort((a, b) => b.created - a.created);
  renderJobs();
  const sel = S.jobs.find((j) => jkey(j) === S.sel);
  if (sel) showJob(sel);
}
$('btnRefresh').onclick = refreshJobs;
setInterval(() => { if (S.jobs.some((j) => j.status === 'queued' || j.status === 'running')) refreshJobs(); }, 5000);
function jobStatus(j) {
  const now = Date.now() / 1000;
  if (j.status === 'done') return `<div class="st ok">✓ Done in ${fmtTime(j.finished - j.started)}</div>` +
    (j.warning ? `<div class="st err">⚠ ${esc(j.warning)}</div>` : '');
  if (j.status === 'error') return `<div class="st err">✗ ${esc(j.error || 'failed')}</div>`;
  if (j.status === 'queued') return `<div class="st">⏳ Waiting in line…</div>`;
  return `<div class="st">${esc(j.stage)} · ${fmtTime(now - j.started)}</div><div class="bar"><i style="width:${j.progress}%"></i></div>`;
}
function renderJobs() {
  const box = $('jobs'), many = S.servers.length > 1;
  if (!S.jobs.length) { box.innerHTML = '<p class="muted">Nothing yet.</p>'; return; }
  box.innerHTML = S.jobs.map((j, i) => `
    <div class="job ${jkey(j) === S.sel ? 'sel' : ''}" data-i="${i}">
      ${j.files.picture ? `<img src="${fileUrl(j, j.files.picture)}" alt="">` : '<div class="ph">📦</div>'}
      <div><div class="name">${esc(j.name)}${many ? `<span class="tag">${esc(label(j._srv))}</span>` : ''}</div>${jobStatus(j)}</div>
      <button class="del" title="Delete">🗑</button>
    </div>`).join('');
  box.querySelectorAll('.job').forEach((el) => {
    el.onclick = (e) => {
      const j = S.jobs[+el.dataset.i];
      if (e.target.classList.contains('del')) return delJob(j);
      S.sel = jkey(j); S.which = null; renderJobs(); showJob(j);
    };
  });
}
async function delJob(j) {
  if (!confirm(`Delete "${j.name}" and its files from ${label(j._srv)}?`)) return;
  try { await api(j._srv, '/jobs/' + j.id, { method: 'DELETE' }); if (S.sel === jkey(j)) { S.sel = null; clearModel(); } refreshJobs(); }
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
  const want = S.which ? jkey(j) + '/' + f[S.which] : '';
  if (want && want !== shown) { shown = want; loadModel(fileUrl(j, f[S.which])); }
  if (!want && j.status !== 'done') { $('viewerEmpty').innerHTML = j.status === 'error' ? 'This job failed.' : 'Working on it… the model shows here when the shape is ready.'; }
}
document.querySelectorAll('#which button').forEach((b) => b.onclick = () => {
  if (b.disabled) return; S.which = b.dataset.f;
  const j = S.jobs.find((x) => jkey(x) === S.sel); if (j) showJob(j);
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

// ---------- batch: many pictures, shared between all connected GPUs ----------
// Each server gets one batch picture at a time (so a stopped server loses at most one). When it is done the model is
// saved into the chosen folder and the job is deleted on the server. A failed picture is tried once more (new seed);
// a picture on a server that is gone for 90 s goes back in line. Reopen later with the same pictures + folder: saved ones are skipped.
const B = { items: [], running: false, dir: null, busy: false, t0: 0, doneSecs: [] };
const IMG = /\.(png|jpe?g|webp|bmp)$/i;
const MODEL_EXT = /\.(glb|fbx|obj|ply|stl)$/i;   // a finished model in the batch: only the steps it still needs (bones)
function cleanName(n) { return n.replace(/\.[^.]+$/, '').replace(/[^\w\- ]+/g, '_').trim().slice(0, 60) || 'model'; }
function addBatchFiles(files) {
  const names = new Set(B.items.map((i) => i.name));
  let n = 0;
  for (const f of files) {
    if (!f.type.startsWith('image/') && !IMG.test(f.name) && !MODEL_EXT.test(f.name)) continue;
    let name = cleanName(f.name), k = 2;
    while (names.has(name)) name = cleanName(f.name) + '_' + k++;
    names.add(name);
    B.items.push({ file: f, name, status: 'pending', srv: null, jid: null, tries: 0, err: '', sentAt: 0 });
    n++;
  }
  toast(`${n} picture${n === 1 ? '' : 's'} added.`);
  markSaved().then(renderBatch);
}
$('bPick').onclick = () => $('bFiles').click();
$('bPickDir').onclick = () => $('bDir').click();
$('bFiles').onchange = (e) => { addBatchFiles([...e.target.files]); e.target.value = ''; };
$('bDir').onchange = (e) => { addBatchFiles([...e.target.files]); e.target.value = ''; };
$('bClear').onclick = () => {
  if (B.running) return toast('Pause the batch first.');
  B.items = B.items.filter((i) => i.status === 'sent'); renderBatch();
};
$('bOut').onclick = async () => {
  if (!window.showDirectoryPicker) return toast('This browser cannot save into a folder: models will be downloaded one by one. Chrome or Edge is best.', 6000);
  try {
    B.dir = await showDirectoryPicker({ id: 'a3m-out', mode: 'readwrite' });
    $('bOutName').textContent = '📁 ' + B.dir.name;
    await markSaved(); renderBatch();
  } catch (e) { if (e.name !== 'AbortError') toast('Could not open the folder: ' + e.message); }
};
async function exists(name) {
  if (!B.dir) return false;
  try { await B.dir.getFileHandle(name); return true; } catch { return false; }
}
async function markSaved() {   // models already in the save folder are not made again
  for (const it of B.items) if (it.status === 'pending' && await exists(it.name + '.glb')) it.status = 'saved';
}
async function writeFile(name, blob) {
  if (B.dir) {
    const fh = await B.dir.getFileHandle(name, { create: true });
    const w = await fh.createWritable(); await w.write(blob); await w.close();
  } else {
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
}
function updateBatchButtons() {
  const left = B.items.filter((i) => i.status === 'pending' || i.status === 'sent').length;
  $('bStart').disabled = B.running || !left || !online().length;
  $('bStart').textContent = B.items.some((i) => i.status === 'done') && left ? '▶ Continue batch' : '▶ Start batch';
  $('bPause').classList.toggle('hidden', !B.running);
}
$('bStart').onclick = () => {
  if (!B.dir && window.showDirectoryPicker && !confirm('No save folder chosen: every model will be downloaded separately (Chrome may ask to allow many downloads). Continue?')) return;
  B.running = true; B.t0 = B.t0 || Date.now();
  B.opt = readOpts(); B.opt.seed = 0;   // each picture gets its own random seed
  updateBatchButtons(); tick();
};
$('bPause').onclick = () => { B.running = false; updateBatchButtons(); toast('Paused: pictures already on a GPU still finish and are saved.'); };
addEventListener('beforeunload', (e) => { if (B.items.some((i) => i.status === 'sent')) { e.preventDefault(); e.returnValue = ''; } });

function batchServerGone(srv) {
  for (const it of B.items) if (it.srv === srv && it.status === 'sent') { it.status = 'pending'; it.srv = null; it.jid = null; }
  srv.batchBusy = false; renderBatch();
}
async function send(it, srv) {
  it.status = 'sent'; it.srv = srv; it.sentAt = Date.now(); srv.batchBusy = true;
  const fd = new FormData();
  fd.append('options', JSON.stringify(B.opt));
  fd.append(MODEL_EXT.test(it.file.name) ? 'model' : 'image', it.file, it.file.name);
  fd.append('name', it.name);
  try { it.jid = (await api(srv, '/jobs', { method: 'POST', body: fd })).id; }
  catch (e) { it.status = 'pending'; it.srv = null; srv.batchBusy = false; it.err = e.message; }
}
async function follow(it) {
  const srv = it.srv;
  if (!srv.online) {   // the GPU went away: after 90 s its picture goes back in line
    if (srv.lostAt && Date.now() - srv.lostAt > 90000) { it.status = 'pending'; it.srv = null; it.jid = null; srv.batchBusy = false; }
    return;
  }
  let j;
  try { j = await api(srv, '/jobs/' + it.jid); }
  catch (e) {   // job gone (server restarted): make it again
    if (/no such job/.test(e.message)) { it.status = 'pending'; it.srv = null; srv.batchBusy = false; }
    return;
  }
  it.stage = j.stage; it.progress = j.progress;
  if (j.status === 'done') {
    const f = j.files, main = (B.opt.rig && f.rigged) || f.textured || f.shape;
    try {
      const job = Object.assign(j, { _srv: srv });
      await writeFile(it.name + '.glb', await (await fetch(fileUrl(job, main))).blob());
      if ($('bZip').checked && f.zip) await writeFile(it.name + '.zip', await (await fetch(fileUrl(job, f.zip))).blob());
      it.status = 'done'; it.secs = (Date.now() - it.sentAt) / 1000; it.by = label(srv); it.warning = j.warning;
      B.doneSecs.push(it.secs);
      api(srv, '/jobs/' + it.jid, { method: 'DELETE' }).catch(() => {});
    } catch (e) { it.err = 'saving failed: ' + e.message; return; }   // try saving again next round
    srv.batchBusy = false;
  } else if (j.status === 'error') {
    it.tries++; it.err = (j.error || 'failed').split('\n')[0].slice(0, 200);
    it.status = it.tries < 2 ? 'pending' : 'failed'; it.srv = null; it.avoid = srv;   // the retry prefers another GPU
    api(srv, '/jobs/' + it.jid, { method: 'DELETE' }).catch(() => {});
    srv.batchBusy = false;
  }
}
async function tick() {
  if (B.busy) return; B.busy = true;
  try {
    await Promise.all(B.items.filter((i) => i.status === 'sent').map(follow));
    if (B.running) {
      for (const srv of online()) {
        if (srv.batchBusy || (B.opt.rig && !srv.h.rig)) continue;
        const it = B.items.find((i) => i.status === 'pending' && i.avoid !== srv)
          || (online().length === 1 && B.items.find((i) => i.status === 'pending'));
        if (!it) continue;
        await send(it, srv);
      }
      if (!B.items.some((i) => i.status === 'pending' || i.status === 'sent')) {
        B.running = false;
        const d = B.items.filter((i) => i.status === 'done').length, f = B.items.filter((i) => i.status === 'failed').length;
        toast(`Batch finished: ${d} made${f ? ', ' + f + ' failed' : ''}. You can stop the notebooks now.`, 10000);
      }
    }
  } finally { B.busy = false; renderBatch(); refreshJobs(); }
}
setInterval(() => { if (B.running || B.items.some((i) => i.status === 'sent')) tick(); }, 6000);

const ICON = { pending: '⏳', sent: '⚙️', done: '✅', saved: '💾', failed: '❌' };
function renderBatch() {
  const c = (s) => B.items.filter((i) => i.status === s).length;
  const total = B.items.length, done = c('done'), saved = c('saved'), failed = c('failed'), sent = c('sent'), pend = c('pending');
  updateBatchButtons();
  if (!total) { $('bStats').innerHTML = ''; $('bList').innerHTML = ''; return; }
  const gpus = Math.max(1, online().filter((s) => !B.opt?.rig || s.h.rig).length);
  const avg = B.doneSecs.length ? B.doneSecs.reduce((a, b) => a + b, 0) / B.doneSecs.length : 0;
  const eta = avg ? fmtTime(avg * (pend + sent) / gpus) : '…';
  const per = {}; B.items.forEach((i) => { if (i.status === 'done') per[i.by] = (per[i.by] || 0) + 1; });
  $('bStats').innerHTML = `<div class="big">${done + saved} / ${total} saved</div>
    <div class="bar"><i style="width:${(done + saved + failed) / total * 100}%"></i></div>
    <div class="muted">${sent} on the GPUs · ${pend} waiting · ${failed} failed${saved ? ` · ${saved} were already in the folder` : ''}<br>
    ${avg ? `about ${fmtTime(avg)} per model per GPU · ` : ''}time left: <b>${pend + sent ? eta : '0'}</b> with ${gpus} GPU${gpus > 1 ? 's' : ''}
    ${Object.keys(per).length ? '<br>' + Object.entries(per).map(([k, v]) => `${esc(k)}: ${v}`).join(' · ') : ''}</div>`;
  const order = { sent: 0, failed: 1, pending: 2, done: 3, saved: 4 };
  const rows = [...B.items].sort((a, b) => order[a.status] - order[b.status]).slice(0, 300);
  $('bList').innerHTML = rows.map((i) => {
    const s = i.status === 'sent' ? `${esc(label(i.srv))} · ${i.progress ?? 0}%` : i.status === 'done' ? `${fmtTime(i.secs)} · ${esc(i.by)}${i.warning ? ' ⚠' : ''}`
      : i.status === 'failed' ? esc(i.err) : i.status === 'saved' ? 'already saved' : i.tries ? 'retry' : '';
    return `<div class="bi ${i.status}" data-n="${esc(i.name)}" title="${esc(i.err || '')}"><span>${ICON[i.status]}</span><span class="n">${esc(i.name)}</span><span class="s">${s}</span></div>`;
  }).join('');
  $('bList').querySelectorAll('.bi.done, .bi.saved').forEach((el) => el.onclick = async () => {
    if (!B.dir) return toast('Open it from your downloads folder.');
    try {
      const file = await (await B.dir.getFileHandle(el.dataset.n + '.glb')).getFile();
      S.sel = null; shown = ''; loadModel(URL.createObjectURL(file));
      $('vInfo').textContent = el.dataset.n + ' (saved on this computer)'; $('downloads').innerHTML = '';
    } catch (e) { toast('Could not open it: ' + e.message); }
  });
}

// ---------- start ----------
(function init() {
  const p = new URLSearchParams(location.search);
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem('a3m-servers') || '[]'); } catch {}
  try { const old = JSON.parse(localStorage.getItem('a3m-server') || 'null'); if (old && !saved.length) saved = [old]; } catch {}
  S.servers = saved.map((s) => ({ url: s.url, key: s.key, label: s.label, online: false, state: 'wait', lostAt: 0 }));
  renderServers();
  S.servers.forEach((s) => check(s).then(renderServers));
  const urls = p.getAll('server'), keys = p.getAll('key');
  urls.forEach((u, i) => addServer(u, keys[i] ?? keys[0] ?? ''));
  if (urls.length) history.replaceState(null, '', location.pathname);   // don't leave the key in the address bar
  updateMake();
})();
window.__a3m = { S, B };   // for debugging in the browser console
