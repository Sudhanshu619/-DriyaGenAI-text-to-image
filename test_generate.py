import torch
from diffusers import DiffusionPipeline

torch.set_num_threads(2)

print("Loading Tiny-SD model...")

pipe = DiffusionPipeline.from_pretrained(
    "./models/tiny-sd",
    torch_dtype=torch.float32,
    local_files_only=True
)

pipe.to("cpu")

print("Model loaded successfully!")

image = pipe(
    "A beautiful sunset over mountains, realistic photography",
    num_inference_steps=20,
height=512,
width=512
).images[0]

image.save("generated_test.png")

print("Image generated successfully!")