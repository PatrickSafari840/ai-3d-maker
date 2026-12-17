# 🧊 AI 3D Maker

Turn a picture into a textured 3D model with **Hunyuan3D 2.1**, then add bones with **UniRig**. It runs free on your own Google Colab GPU (T4).

**Use it:** https://patricksafari840.github.io/ai-3d-maker/

1. Open the notebook: [colab/ai_3d_maker.ipynb](https://colab.research.google.com/github/PatrickSafari840/ai-3d-maker/blob/main/colab/ai_3d_maker.ipynb)
2. **Runtime ▸ Change runtime type ▸ T4 GPU**, then **Runtime ▸ Run all** (15 to 20 minutes the first time).
3. Click the **Open AI 3D Maker** link at the bottom. The page connects to your Colab.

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
