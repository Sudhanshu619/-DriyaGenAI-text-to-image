
import gc
import os
import random
import time
from datetime import datetime

import gradio as gr
import torch
from diffusers import (
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler,
    LCMScheduler,
)
from PIL import Image
import requests
from io import BytesIO

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM_LORA_ID = "latent-consistency/lcm-lora-sdv1-5"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_NEGATIVE = (
    "blurry, low quality, lowres, deformed, bad anatomy, extra fingers, "
    "extra limbs, watermark, text, signature, jpeg artifacts"
)
QUALITY_SUFFIX = ", highly detailed, sharp focus, high quality"

# Scene styles: (prompt suffix, extra negative prompt)
STYLES = {
    "None": ("", ""),
    "🎬 Cinematic": (
        ", cinematic lighting, dramatic atmosphere, depth of field, film still, 35mm",
        ", cartoon, illustration"),
    "📷 Photorealistic": (
        ", ultra realistic photography, natural light, DSLR, 85mm lens, detailed texture",
        ", painting, cartoon, 3d render"),
    "🏯 Indian Miniature": (
        ", Indian miniature painting style, Mughal and Rajput art, intricate details, "
        "rich warm colors, gold accents, ornate border",
        ", photo, realistic, 3d render, modern"),
    "🌸 Anime": (
        ", anime style, vibrant colors, clean lineart, studio quality, beautiful scenery",
        ", photo, realistic, 3d render"),
    "🐉 Fantasy Art": (
        ", epic fantasy concept art, magical atmosphere, volumetric light, "
        "highly detailed digital painting",
        ", photo, low quality"),
    "🌃 Cyberpunk": (
        ", cyberpunk, neon lights, rain, futuristic city, cinematic, highly detailed",
        ", daylight, rural, cartoon"),
    "🎨 Watercolor": (
        ", watercolor painting, soft washes, paper texture, delicate brush strokes",
        ", photo, 3d render, sharp digital"),
}

torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

print("Loading DrushyaGen AI model (Stable Diffusion 1.5)...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    dtype=torch.float32,
    safety_checker=None,          # saves ~1.2 GB RAM (NSFW filter is off)
    requires_safety_checker=False
).to("cpu")
# DPM++ gives the same quality in fewer steps than the default scheduler
DPM_SCHEDULER = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config, use_karras_sigmas=True
)
LCM_SCHEDULER = LCMScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = DPM_SCHEDULER

# LCM-LoRA: 4-6 step "Fast mode" (downloaded once, ~135 MB)
LCM_AVAILABLE = False
try:
    pipe.load_lora_weights(LCM_LORA_ID, adapter_name="lcm")
    LCM_AVAILABLE = True
except Exception as e:
    print(f"LCM-LoRA not available, Fast mode disabled: {e}")


def set_lcm(active):
    """Turn LCM-LoRA on/off. Weight 0 plus disable_lora, so it is surely off."""
    if not LCM_AVAILABLE:
        return
    if active:
        pipe.enable_lora()
        pipe.set_adapters(["lcm"], adapter_weights=[1.0])
    else:
        pipe.set_adapters(["lcm"], adapter_weights=[0.0])
        pipe.disable_lora()


try:
    set_lcm(False)  # off until Fast mode is chosen
except Exception as e:
    print(f"LCM-LoRA not available, Fast mode disabled: {e}")

pipe.enable_attention_slicing()
pipe.vae.enable_slicing()
gc.collect()
print("Model ready!")

# Sample images
samples = [
    ("Cute Puppy", "https://images.unsplash.com/photo-1552053831-71594a27632d?w=500"),
    ("Fantasy Castle", "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=500"),
    ("Dream Cottage", "https://images.unsplash.com/photo-1449158743715-0a90ebb6d2d8?w=500"),
    ("Colorful Macaw", "https://images.unsplash.com/photo-1452570053594-1b985d6ea890?w=500"),
    ("Lake View", "https://images.unsplash.com/photo-1470770841072-f978cf4d019e?w=500"),
    ("Future City", "https://images.unsplash.com/photo-1519608487953-e999c86e7455?w=500")
]

prompts = [
    "A cute golden retriever puppy in a green garden, professional photography",
    "A magical fantasy castle above the clouds, cinematic lighting",
    "A beautiful wooden cottage in a peaceful forest",
    "A colorful blue and yellow macaw parrot sitting on a branch, wildlife photography",
    "A crystal clear mountain lake surrounded by snowy mountains",
    "A futuristic neon city at night, cinematic cyberpunk photography"
]

def generate(prompt, negative_prompt, steps, guidance, seed, enhance, fast,
             size, style="None", progress=gr.Progress()):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    if fast and LCM_AVAILABLE:
        # LCM needs very few steps and low guidance (no negative prompt effect)
        pipe.scheduler = LCM_SCHEDULER
        set_lcm(True)
        steps = min(int(steps), 6)
        guidance = min(float(guidance), 2.0)
        negative_prompt = None
    else:
        pipe.scheduler = DPM_SCHEDULER
        set_lcm(False)

    steps = int(steps)
    seed = int(seed) if seed is not None else -1
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    generator = torch.Generator("cpu").manual_seed(seed)

    style_suffix, style_negative = STYLES.get(style, ("", ""))
    full_prompt = prompt.strip() + style_suffix + (QUALITY_SUFFIX if enhance else "")
    if negative_prompt is not None and style_negative:
        negative_prompt = (negative_prompt or "") + style_negative

    print(f"[generate] mode={'FAST/LCM' if fast and LCM_AVAILABLE else 'NORMAL/DPM'} "
          f"scheduler={type(pipe.scheduler).__name__} "
          f"active_adapters={pipe.get_active_adapters() if LCM_AVAILABLE else []} "
          f"steps={steps} guidance={guidance} size={size} seed={seed} style={style}\n"
          f"[generate] prompt: {full_prompt}\n"
          f"[generate] negative: {negative_prompt}")

    def on_step_end(pipeline, step, timestep, callback_kwargs):
        progress((step + 1) / steps, desc=f"Step {step + 1}/{steps}")
        return callback_kwargs

    started = time.perf_counter()
    with torch.inference_mode():
        result = pipe(
            full_prompt,
            negative_prompt=(negative_prompt or "").strip() or None,
            num_inference_steps=steps,
            guidance_scale=float(guidance),
            height=int(size),
            width=int(size),
            generator=generator,
            callback_on_step_end=on_step_end
        )

    elapsed = time.perf_counter() - started
    print(f"[generate] done in {elapsed:.1f}s ({elapsed / steps:.1f}s per step)")

    image = result.images[0]
    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_seed{seed}.png"
    image.save(os.path.join(OUTPUT_DIR, filename))

    gc.collect()
    return image, seed

def select_example(evt: gr.SelectData):
    index = evt.index
    if isinstance(index, tuple):
        index = index[0]
    return prompts[index]

def load_samples():
    gallery_images = []

    for title, url in samples:
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            gallery_images.append((img, title))
        except Exception as e:
            print(f"Could not load {title}: {e}")

    return gallery_images

css = """
.gradio-container {
    max-width: 1500px !important;
    background: #080d20 !important;
    color: white !important;
}

body {
    background: #080d20 !important;
}

#hero {
    background: linear-gradient(110deg,#21104e,#102b60);
    border: 1px solid #493b9c;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
    margin-bottom: 20px;
}

#hero h1 {
    font-size: 42px;
    margin: 0;
    color: white;
}

#hero p {
    color: #d4c8ff;
}

.panel {
    background: #151a35;
    border: 1px solid #393d69;
    border-radius: 16px;
    padding: 18px;
}

#generate {
    background: linear-gradient(90deg,#852cff,#168bff);
    color: white;
    border: none;
    font-weight: bold;
    min-height: 52px;
}

#gallery-title {
    color: white;
    font-size: 25px;
    font-weight: bold;
    margin: 25px 0 12px;
}

footer {
    display: none !important;
}
"""

theme = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="blue",
    neutral_hue="slate"
)

with gr.Blocks(title="DrushyaGen AI") as demo:

    gr.HTML("""
    <div id="hero">
        <h1>🎨 DrushyaGen AI</h1>
        <p style="font-size:22px">Imagine. Generate. Create.</p>
        <p>✨ AI Image Generator | Powered by Stable Diffusion 1.5</p>
    </div>
    """)

    with gr.Row(equal_height=True):

        with gr.Column(scale=1, elem_classes="panel"):
            gr.Markdown("## ✨ Enter Your Prompt")

            prompt = gr.Textbox(
                label="Describe your imagination",
                placeholder="A beautiful sunset over mountains...",
                lines=5
            )

            style = gr.Dropdown(
                choices=list(STYLES.keys()),
                value="🎬 Cinematic",
                label="🎭 Scene Style"
            )

            fast = gr.Checkbox(
                value=LCM_AVAILABLE,
                interactive=LCM_AVAILABLE,
                label="⚡ Fast mode (LCM) - use 4-6 steps, guidance 1-2"
            )

            negative_prompt = gr.Textbox(
                label="Negative prompt (what to avoid)",
                value=DEFAULT_NEGATIVE,
                lines=2
            )

            steps = gr.Slider(
                minimum=4,
                maximum=30,
                value=15,
                step=1,
                label="⚙️ Inference Steps"
            )

            guidance = gr.Slider(
                minimum=1,
                maximum=15,
                value=7.5,
                step=0.5,
                label="🎯 Guidance Scale"
            )

            with gr.Row():
                seed = gr.Number(
                    value=-1,
                    precision=0,
                    label="🎲 Seed (-1 = random)"
                )
                enhance = gr.Checkbox(
                    value=True,
                    label="✨ Auto-enhance prompt"
                )

            size = gr.Dropdown(
                # SD 1.5 is trained at 512; below ~384 output turns to noise
                choices=[("512 × 512 (best quality, recommended)", 512),
                         ("384 × 384 (faster, lower quality)", 384)],
                value=512,
                label="🖼️ Image Size"
            )

            generate_btn = gr.Button(
                "✨ Generate Image",
                elem_id="generate"
            )

        with gr.Column(scale=1, elem_classes="panel"):
            gr.Markdown("## 🖼️ Generated Image")

            output = gr.Image(
    label="Your Creation",
    height=430,
    type="pil"

            )

            used_seed = gr.Number(
                label="Seed used (copy it into the Seed box to reproduce)",
                interactive=False,
                precision=0
            )

    generate_btn.click(
        fn=generate,
        inputs=[prompt, negative_prompt, steps, guidance, seed, enhance, fast, size, style],
        outputs=[output, used_seed]
    )

    gr.HTML(
        '<div id="gallery-title">⭐ Explore Sample Images</div>'
        '<p style="color:#b9c4e8">Click any image to use its prompt.</p>'
    )

    gallery = gr.Gallery(
        value=load_samples,
        label="Choose Your Inspiration",
        columns=3,
        rows=2,
        height="auto",
        object_fit="cover",
        allow_preview=True,
        show_label=False
    )

    gallery.select(
        fn=select_example,
        inputs=None,
        outputs=prompt
    )

    gr.Markdown("""
    <center>
    <p style="color:#aab4d5">
    © 2026 DrushyaGen AI | Imagine. Generate. Create.
    </p>
    </center>
    """)

demo.launch(theme=theme, css=css)
