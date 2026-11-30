<div align="center">

# 🎨 DrushyaGen AI

**Imagine. Generate. Create.**

Fast text-to-image generation with Stable Diffusion 1.5 and LCM: a 512×512 image in **4 steps**,
running on an ordinary CPU. Includes a Gradio web app, a one-command model build, and Hugging Face publishing.

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-DrushyaGen%20Fast%20v1-yellow)](https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image)
[![License: OpenRAIL-M](https://img.shields.io/badge/license-CreativeML%20OpenRAIL--M-blue)](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Diffusers](https://img.shields.io/badge/%F0%9F%A7%A8%20diffusers-0.43-orange)
![Gradio](https://img.shields.io/badge/Gradio-6-F97316)
![No GPU required](https://img.shields.io/badge/GPU-not%20required-success)

<table>
  <tr>
    <td><img src="https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image/resolve/main/samples/sample_1.png" width="200" alt="Palace on a lake at sunset"></td>
    <td><img src="https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image/resolve/main/samples/sample_2.png" width="200" alt="Golden retriever puppy in a garden"></td>
    <td><img src="https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image/resolve/main/samples/sample_3.png" width="200" alt="Neon cyberpunk city in the rain"></td>
    <td><img src="https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image/resolve/main/samples/sample_4.png" width="200" alt="Macaw parrot on a branch"></td>
  </tr>
</table>

<sub>All four generated in 4 steps with DrushyaGen Fast v1. No negative prompt, no post-processing.</sub>

</div>

---

## Contents
- [What's inside](#whats-inside)
- [Quick start: use the published model](#quick-start-use-the-published-model)
- [Run the web app](#run-the-web-app)
- [Build the model yourself](#build-the-model-yourself)
- [Publish to Hugging Face](#publish-to-hugging-face)
- [Train your own style (LoRA)](#train-your-own-style-lora)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [License and responsible use](#license-and-responsible-use)

## What's inside

| Part | What it does |
|---|---|
| **DrushyaGen Fast v1** | A ready-to-use model on [Hugging Face](https://huggingface.co/Sudhanshu619/DriyaGenAI-text-to-image): [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8) with [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) fused in. 4–8 steps per image, no extra setup. |
| **Web app** (`app_sd15.py`) | Gradio UI with scene styles, a Fast (LCM) mode, seed control, prompt auto-enhance and an inspiration gallery. |
| **Model export** (`model_export/`) | Builds the merged model, renders samples, writes the model card and uploads it to the Hub. |
| **Training kit** (`training/`) | Prepares your images and trains a custom style LoRA on a free Colab or Kaggle GPU. |

**How it gets fast.** A standard Stable Diffusion 1.5 model needs 25–50 denoising steps per image.
A [Latent Consistency Model](https://arxiv.org/abs/2311.05556) LoRA teaches it to reach a clean image in about 4.
DrushyaGen merges that LoRA permanently into DreamShaper 8 and saves the matching `LCMScheduler`
as the default, so `from_pretrained` alone gives you 4-step generation.

## Quick start: use the published model

```bash
pip install diffusers transformers accelerate safetensors torch
```

```python
import torch
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    "Sudhanshu619/DriyaGenAI-text-to-image", torch_dtype=dtype
).to(device)

image = pipe("a lighthouse on a cliff at golden hour, oil painting",
             num_inference_steps=4, guidance_scale=1.5).images[0]
image.save("lighthouse.png")
```

| Setting | Use | Why |
|---|---|---|
| Steps | **4–8** | LCM converges fast. More rarely helps. |
| Guidance scale | **1.0–2.0** | Higher values over-saturate the image. |
| Size | **512 × 512** | SD 1.5's native resolution. |

The first run downloads about 2.7 GB. On a laptop CPU, a 4-step image takes about 2 minutes; a GPU is much faster.

## Run the web app

```bash
git clone https://github.com/Sudhanshu619/-DriyaGenAI-text-to-image.git
cd -DriyaGenAI-text-to-image

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python app_sd15.py
```

Open **http://127.0.0.1:7860**. The first launch downloads Stable Diffusion 1.5 (~4 GB) and the LCM-LoRA (~135 MB).
Plan on about **8 GB of RAM**.

**Features**
- 🎭 **Scene styles:** Cinematic, Photorealistic, Indian Miniature, Anime, Fantasy Art, Cyberpunk, Watercolor
- ⚡ **Fast mode (LCM):** 4–6 steps, guidance 1–2
- 🎯 **Normal mode:** DPM++ (Karras) at ~15 steps with a negative prompt
- 🎲 **Seed control:** reuse a seed to reproduce an image exactly
- ✨ **Auto-enhance:** adds quality keywords to your prompt
- 💾 Every image is saved to `outputs/` with its timestamp and seed

> `app.py` is a lighter version built on [segmind/tiny-sd](https://huggingface.co/segmind/tiny-sd).
> It expects a local copy of that model in `models/tiny-sd`.

## Build the model yourself

`model_export/build_model.py` reproduces DrushyaGen Fast v1 from public models:

```bash
python model_export/build_model.py --repo-id <hf-user>/<model-name>
```

It will:
1. Download **DreamShaper 8** (or any SD 1.5 model passed with `--base`).
2. Fuse the **LCM-LoRA**, plus your own style LoRA if you pass `--style-lora`.
3. Set `LCMScheduler` as the default and keep the NSFW safety checker.
4. Render 4 sample images to check quality.
5. Save fp16 safetensors in the standard 🧨 Diffusers layout, plus a model card.

Output goes to `models/drushyagen-fast-v1/`. It runs on a CPU in about 10–20 minutes the first time.

| Option | Default | Purpose |
|---|---|---|
| `--base` | `Lykon/dreamshaper-8` | Any SD 1.5-based Diffusers model |
| `--style-lora` | none | Your trained LoRA (`.safetensors` file or folder) |
| `--style-scale` | `0.8` | Strength of the style LoRA |
| `--trigger` | `drushyagen style` | Trigger phrase used in training |
| `--no-samples` | off | Skip sample rendering |

> The generated README is a basic card. The published card is kept in
> [`model_export/MODEL_CARD.md`](model_export/MODEL_CARD.md); copy it over before you upload.

## Publish to Hugging Face

```bash
hf auth login     # token with Write access: https://huggingface.co/settings/tokens
hf upload <hf-user>/<model-name> models/drushyagen-fast-v1 .
```

Or run `python model_export/upload_model.py --repo-id <hf-user>/<model-name>`, which creates the repo as **private**
(add `--public` to skip that). Upload **only** the model folder, never the project root, or your `venv/` goes too.

## Train your own style (LoRA)

Teach the model a consistent look, such as a brand style, an art style or a subject, from 20–100 images:

1. Put images in `training/raw_images/`, with optional `.txt` captions next to them.
2. `python training/prepare_dataset.py --trigger "drushyagen style"`
3. Train on a free **Colab or Kaggle GPU** with the Diffusers LoRA script.
4. Fuse it in: `python model_export/build_model.py --style-lora path/to/pytorch_lora_weights.safetensors`

The full walkthrough is in [`training/README.md`](training/README.md). Only train on images you own or are licensed to use.

## Project structure

```
.
├── app_sd15.py              # Main Gradio app (SD 1.5 + LCM fast mode)
├── app.py                   # Lightweight app (tiny-sd)
├── test_generate.py         # One-off generation test (tiny-sd)
├── requirements.txt
├── model_export/
│   ├── build_model.py       # Build DrushyaGen Fast v1
│   ├── upload_model.py      # Upload to the Hugging Face Hub
│   └── MODEL_CARD.md        # Published Hugging Face model card
├── training/
│   ├── prepare_dataset.py   # Images -> 512×512 dataset + metadata.jsonl
│   └── README.md            # LoRA training guide
├── models/                  # Built and downloaded weights (git-ignored)
└── outputs/                 # Generated images (git-ignored)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Images look burned or over-saturated | Lower guidance to 1.0–2.0 and keep steps at 4–8. |
| Noisy or broken images | Use 512 × 512. Smaller sizes degrade quickly with SD 1.5. |
| `ImportError ... torch._dynamo` on the very first run | A one-off first-import issue. Run the command again. |
| Windows warning about symlinks in the HF cache | Harmless. Enable Developer Mode to silence it and save disk space. |
| `requires torchvision` warning | Harmless. Transformers falls back to a PIL image processor. |
| Out of memory | Close other apps, use Fast mode, or run on a GPU. |
| Model fails to load with an older `transformers` | Rebuild with the current `build_model.py`, which writes files compatible with transformers 4.x and 5.x. |

## License and responsible use

The model and app are derivatives of Stable Diffusion 1.5 and are released under
**[CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)**.
Commercial use is allowed, but you must follow the license's use restrictions and pass them on to your users.

- The published model **includes the NSFW safety checker, on by default**.
- `app_sd15.py` turns the safety checker **off** to save about 1.2 GB of RAM for local use.
  **Turn it back on before you run the app as a public service.**
- Don't generate images of real people without their consent, or content meant to deceive.
- Outputs can reflect biases in SD 1.5's LAION training data.

## Credits

[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CompVis, Stability AI, Runway) ·
[DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8) (Lykon) ·
[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) (Latent Consistency Models team) ·
[🧨 Diffusers](https://github.com/huggingface/diffusers) and [Gradio](https://www.gradio.app/) (Hugging Face)

<div align="center">
<sub>Developed at <a href="https://sdlccorp.com/">SDLC Corp</a>.</sub>
</div>
