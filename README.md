# 🧊 AI 3D Maker

Turn a picture into a textured 3D model with **Hunyuan3D 2.1**, then add bones with **UniRig**. It runs free on your own Google Colab GPU (T4) and/or Kaggle GPUs (2 × T4), at the same time.

**Use it:** https://patricksafari840.github.io/ai-3d-maker/

1. Open the notebook: [colab/ai_3d_maker.ipynb](https://colab.research.google.com/github/PatrickSafari840/ai-3d-maker/blob/main/colab/ai_3d_maker.ipynb)
2. **Runtime ▸ Change runtime type ▸ T4 GPU**, then **Runtime ▸ Run all** (15 to 20 minutes the first time).
3. Click the **Open AI 3D Maker** link at the bottom. The page connects to your Colab.

**More GPUs (Kaggle, 2 × T4, 30 hours a week):** open [kaggle/ai_3d_maker_kaggle.ipynb](https://www.kaggle.com/kernels/welcome?src=https://github.com/PatrickSafari840/ai-3d-maker/blob/main/kaggle/ai_3d_maker_kaggle.ipynb) on Kaggle,
set **Session options ▸ Accelerator ▸ GPU T4 x2** and **Internet ▸ on** (needs a phone-verified account), **Run All**, and click its link.
It starts one server per GPU; the page adds them next to Colab, so you can have 3 GPUs working at once.

**Batch:** add many pictures (or a folder), choose a save folder on your computer, press Start. Each connected GPU takes
the next picture when it is free; each finished model is saved into the folder. If a GPU stops, its picture goes to another one.
A failed picture is tried once more on another GPU. Start again later with the same pictures and folder: saved models are skipped.

## What it does
- Picture ➜ shape (draft / normal / high), cleaned and reduced to the number of faces you pick
- PBR texture (colour + metal + roughness) painted from the picture
- Bones + skin weights (UniRig), with a "wiggle test" in the viewer
- Or upload your own model (.glb .obj .fbx .ply .stl) to texture it and/or add bones
- Downloads: .glb, .obj, .stl, rigged .glb and .fbx, or everything as a .zip

## Files
| File | What |
|---|---|
| `index.html`, `style.css`, `app.js` | The web page (GitHub Pages, three.js viewer) |
| `server/server.py` | The job server that runs on Colab (Flask + cloudflared tunnel, protected by a random key) |
| `colab/make_nb.py` | Writes `colab/ai_3d_maker.ipynb` |
| `kaggle/make_kaggle_nb.py` | Writes `kaggle/ai_3d_maker_kaggle.ipynb` (same install scripts, one server per GPU) |

## Limits on the free T4 (15 GB)
Hunyuan3D 2.1 needs about 10 GB for the shape and 21 GB for full texture quality. The server loads one model at a time
and uses 6 texture views at 512 px ("fast" and "normal"); "high" (8 views at 768 px) may run out of memory.
UniRig is switched to standard attention and float32 because the T4 has no flash-attention 2.

## Licences
- Hunyuan3D 2.1: [Tencent Hunyuan 3D 2.1 Community License](LICENSE-Hunyuan3D-2.1.txt). Not available in the European Union, United Kingdom or South Korea.
  Tencent Hunyuan 3D 2.1 is licensed under the Tencent Hunyuan 3D 2.1 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved.
  The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate. Tencent is not affiliated with, and does not sponsor or endorse, this tool.
- UniRig: MIT (VAST AI Research).
- This page and server code: MIT, by Patrick Safari. The model code and weights are downloaded from their official sources; nothing of them is copied here.
