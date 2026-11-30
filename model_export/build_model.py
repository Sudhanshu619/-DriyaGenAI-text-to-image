"""
Build the DrushyaGen model folder, ready to upload to the Hugging Face Hub.

What it does:
  1. Loads a base model (default: DreamShaper 8, an improved SD 1.5).
  2. Fuses the LCM-LoRA into it, so the model makes good images in 4-8 steps.
  3. Optionally fuses your own trained style LoRA (--style-lora).
  4. Sets the matching scheduler as the default and keeps the NSFW safety checker.
  5. Saves everything in diffusers format (fp16 safetensors, ~2 GB),
     renders sample images, and writes the model card (README.md).

Run (CPU is fine, takes ~5-15 min the first time, downloads ~4 GB):
    python model_export/build_model.py
    python model_export/build_model.py --style-lora path/to/pytorch_lora_weights.safetensors
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from diffusers import LCMScheduler, StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from transformers import CLIPImageProcessor

HERE = Path(__file__).resolve().parent
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
SAMPLE_PROMPTS = [
    "a majestic palace on a lake at sunset, cinematic lighting, highly detailed",
    "a cute golden retriever puppy in a green garden, professional photography",
    "a futuristic neon city at night in the rain, cyberpunk",
    "a colorful macaw parrot on a branch, wildlife photography",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Lykon/dreamshaper-8",
                    help="any SD 1.5-based diffusers model, e.g. stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--style-lora", default=None,
                    help="optional: your trained DrushyaGen LoRA (.safetensors file or folder)")
    ap.add_argument("--style-scale", type=float, default=0.8)
    ap.add_argument("--trigger", default="drushyagen style",
                    help="trigger phrase used when the style LoRA was trained")
    ap.add_argument("--repo-id", default="Sudhanshu619/DriyaGenAI-text-to-image",
                    help="final Hub name, only used in the model card text")
    ap.add_argument("--out", default=str(HERE.parent / "models" / "drushyagen-fast-v1"))
    ap.add_argument("--no-samples", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(torch.get_num_threads())

    print(f"Loading base model {args.base} ...")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base,
        torch_dtype=torch.float32,  # fuse in fp32 for accuracy, save as fp16 later
        safety_checker=StableDiffusionSafetyChecker.from_pretrained(
            "CompVis/stable-diffusion-safety-checker"),
        feature_extractor=CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32"),
    )

    adapters, weights = [], []
    print("Loading LCM-LoRA ...")
    pipe.load_lora_weights(LCM_LORA, adapter_name="lcm")
    adapters.append("lcm"); weights.append(1.0)

    if args.style_lora:
        print(f"Loading style LoRA {args.style_lora} ...")
        p = Path(args.style_lora)
        if p.is_file():
            pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name="style")
        else:
            pipe.load_lora_weights(str(p), adapter_name="style")
        adapters.append("style"); weights.append(args.style_scale)

    pipe.set_adapters(adapters, adapter_weights=weights)
    print("Fusing LoRA weights into the model ...")
    pipe.fuse_lora(adapter_names=adapters, lora_scale=1.0)
    pipe.unload_lora_weights()

    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    if not args.no_samples:
        print("Rendering sample images (4 steps each) ...")
        (out / "samples").mkdir(exist_ok=True)
        for i, prompt in enumerate(SAMPLE_PROMPTS, 1):
            if args.style_lora:
                prompt = f"{args.trigger}, {prompt}"
            g = torch.Generator("cpu").manual_seed(42 + i)
            img = pipe(prompt, num_inference_steps=4, guidance_scale=1.5,
                       generator=g).images[0]
            img.save(out / "samples" / f"sample_{i}.png")
            print(f"  sample_{i}.png  <- {prompt}")

    print(f"Saving model to {out} (fp16 safetensors) ...")
    pipe.to(torch.float16)
    pipe.save_pretrained(out, safe_serialization=True)
    make_compatible(out, args.base)

    write_model_card(out, args)
    print("\nDone. Look at the images in samples/ and edit README.md if needed,")
    print("then upload with:  python model_export/upload_model.py --repo-id", args.repo_id)


def make_compatible(out: Path, base: str):
    """transformers 5 saves only tokenizer.json and names the PIL image processor
    class, which transformers 4.x cannot load. Restore the classic files."""
    for name in ("vocab.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json"):
        try:
            src = hf_hub_download(base, f"tokenizer/{name}")
        except Exception:
            continue
        shutil.copyfile(src, out / "tokenizer" / name)
    index_path = out / "model_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("feature_extractor", [None, None])[1] == "CLIPImageProcessorPil":
        index["feature_extractor"] = ["transformers", "CLIPImageProcessor"]
        index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def write_model_card(out: Path, args):
    styled = bool(args.style_lora)
    trigger_line = (f"\ninstance_prompt: {args.trigger}" if styled else "")
    prompt_prefix = f"{args.trigger}, " if styled else ""
    gallery = "\n".join(
        f"| ![sample {i}](samples/sample_{i}.png) | {prompt_prefix}{p} |"
        for i, p in enumerate(SAMPLE_PROMPTS, 1)
    ) if (out / "samples").exists() else "_(add sample images here)_"

    card = f"""---
license: creativeml-openrail-m
base_model: {args.base}
library_name: diffusers
pipeline_tag: text-to-image{trigger_line}
tags:
- text-to-image
- stable-diffusion
- stable-diffusion-1.5
- lcm
- diffusers
---

# DrushyaGen Fast v1

**Imagine. Generate. Create.** A fast text-to-image model that makes a 512×512 image
in **4–8 steps**, so it is usable even on a CPU.

It is [{args.base}](https://huggingface.co/{args.base}) with the
[LCM-LoRA](https://huggingface.co/{LCM_LORA}) fused in{' and the DrushyaGen style LoRA (scale ' + str(args.style_scale) + ')' if styled else ''},
and the LCM scheduler set as default. Made for the
[DrushyaGen AI app](https://github.com/Sudhanshu619/-DriyaGenAI-text-to-image).

## Samples
| Image | Prompt |
|---|---|
{gallery}

## Usage
```python
import torch
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
pipe = StableDiffusionPipeline.from_pretrained("{args.repo_id}", torch_dtype=dtype).to(device)

image = pipe("{prompt_prefix}a majestic palace on a lake at sunset",
             num_inference_steps=4, guidance_scale=1.5).images[0]
image.save("drushyagen.png")
```

### Recommended settings
| Setting | Value |
|---|---|
| Steps | 4–8 |
| Guidance scale | 1.0–2.0 (higher values burn the image) |
| Size | 512 × 512 |
| Negative prompt | little effect at low guidance; usually not needed |
{f'| Trigger phrase | `{args.trigger}` |' if styled else ''}

## How it was made
- Base: `{args.base}` (Stable Diffusion 1.5 architecture)
- Fused: `{LCM_LORA}` at scale 1.0{f'; DrushyaGen style LoRA at scale {args.style_scale}' if styled else ''}
- Scheduler: `LCMScheduler`
- Weights stored in fp16 safetensors
- The standard Stable Diffusion NSFW safety checker is included and on by default.
{'''
## Training data
_Describe the images the style LoRA was trained on: how many, where they came from,
and confirm you have the rights to use them._
''' if styled else ''}
## Limitations
- 512×512 only gives good results; other sizes degrade quickly.
- Weak at legible text, hands, and complex scenes with many objects.
- Inherits the biases of Stable Diffusion 1.5 and its training data (LAION).

## License
CreativeML OpenRAIL-M, inherited from Stable Diffusion 1.5. You must follow its
[use restrictions](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
and pass them on to anyone you share the model or its outputs with.
"""
    (out / "README.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
