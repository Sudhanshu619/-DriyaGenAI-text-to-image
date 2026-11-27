# 🎨 DrushyaGen AI

**Imagine. Generate. Create.** A text-to-image app: type a prompt, get an image.
Built with [Gradio](https://www.gradio.app/) and
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
via 🤗 Diffusers. Runs on a CPU, no GPU required.

## Features
- **Scene styles**: Cinematic, Photorealistic, Indian Miniature, Anime, Fantasy Art, Cyberpunk, Watercolor
- **⚡ Fast mode**: [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) generates an image in 4-6 steps
- **Normal mode**: DPM++ (Karras) scheduler at about 15 steps, with a negative prompt
- Guidance scale, seed control (reproducible results), and prompt auto-enhance
- Every image is saved to `outputs/` with its timestamp and seed

## Run locally
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python app_sd15.py
```
Then open http://127.0.0.1:7860.

The first run downloads Stable Diffusion 1.5 (~4 GB) and the LCM-LoRA (~135 MB)
from Hugging Face. About 8 GB of RAM is needed. Close other heavy apps on smaller machines.

## Files
| File | What it is |
|---|---|
| `app_sd15.py` | Main app (Stable Diffusion 1.5) |
| `app.py` | Lightweight app using a local copy of [segmind/tiny-sd](https://huggingface.co/segmind/tiny-sd) in `models/tiny-sd` |
| `test_generate.py` | One-off generation test with tiny-sd |
| `training/` | Tools to train your own DrushyaGen style as a LoRA (see `training/README.md`) |

## Tips
- Keep the image size at **512 × 512**. SD 1.5 was trained at 512 and smaller sizes look noisy.
- Write clear, non-contradictory prompts, e.g. `a bouquet of black roses, dark velvet petals, studio photo`.
- On a CPU, Fast mode is the quickest. For speed, run on a GPU (e.g. a Hugging Face Space with ZeroGPU).

## Credits & license
- Base model: Stable Diffusion 1.5, under the
  [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) license,
  whose use restrictions apply to this app and the images it generates.
- Fast mode: LCM-LoRA by latent-consistency.
- Note: the NSFW safety checker is turned off in `app_sd15.py` to save memory.
  Turn it back on before running this as a public service.
