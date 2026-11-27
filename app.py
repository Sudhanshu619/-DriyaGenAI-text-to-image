import torch
import gradio as gr
from diffusers import DiffusionPipeline

torch.set_num_threads(2)

print("Loading DrushyaGen AI model...")

pipe = DiffusionPipeline.from_pretrained(
    "./models/tiny-sd",
    dtype=torch.float32,
    local_files_only=True
)

pipe.to("cpu")

print("Model ready!")


def generate_image(prompt, resolution, steps):
    if not prompt.strip():
        raise gr.Error("Please enter a prompt!")

    size = int(resolution)

    image = pipe(
        prompt,
        num_inference_steps=int(steps),
        height=size,
        width=size
    ).images[0]

    image.save("generated_test.png")

    return image


with gr.Blocks(title="DrushyaGen AI") as demo:

    gr.Markdown("# 🎨 DrushyaGen AI")
    gr.Markdown("### Imagine. Generate. Create.")

    prompt = gr.Textbox(
        label="Enter your prompt",
        placeholder="Describe the image you want to generate...",
        lines=3
    )

    with gr.Row():
        resolution = gr.Dropdown(
            choices=["256", "512"],
            value="512",
            label="Image Resolution"
        )

        steps = gr.Slider(
            minimum=4,
            maximum=20,
            value=8,
            step=1,
            label="Inference Steps"
        )

    generate_btn = gr.Button("✨ Generate Image")

    output = gr.Image(label="Generated Image", type="pil")

    generate_btn.click(
        fn=generate_image,
        inputs=[prompt, resolution, steps],
        outputs=output
    )

demo.launch()