# DrushyaGen LoRA training

Goal: teach Stable Diffusion 1.5 your own style, producing `drushyagen-lora`
(a small `.safetensors` file) that the app can load.

Training needs a GPU. This laptop has none, so train on **Google Colab** or
**Kaggle** (free GPU). Everything else runs locally.

## Step 1 - Dataset (local)
1. Put 20-100 images in `training/raw_images/`.
   Use only images you own or that are licensed for training.
   Keep the style/subject consistent.
2. (Recommended) add a caption file per image, same name: `img01.jpg` -> `img01.txt`
   e.g. `a temple at sunrise, warm colors`
3. Run:
   ```
   python training/prepare_dataset.py --trigger "drushyagen style"
   ```
4. Result: `training/dataset/train/` (512x512 images + `metadata.jsonl`).
   Zip that folder and upload it to Colab/Kaggle.

## Step 2 - Train (Colab / Kaggle GPU)
In a notebook with GPU runtime:

```python
!pip install -q diffusers transformers accelerate peft datasets bitsandbytes safetensors
!wget -q https://raw.githubusercontent.com/huggingface/diffusers/main/examples/text_to_image/train_text_to_image_lora.py
!unzip -q train.zip -d dataset      # so you have dataset/train/metadata.jsonl
```

```python
!accelerate launch train_text_to_image_lora.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --train_data_dir="dataset" \
  --caption_column="text" \
  --resolution=512 --center_crop \
  --train_batch_size=1 --gradient_accumulation_steps=4 \
  --max_train_steps=1500 \
  --learning_rate=1e-4 --lr_scheduler="cosine" --lr_warmup_steps=0 \
  --rank=8 \
  --mixed_precision="fp16" \
  --seed=42 \
  --output_dir="drushyagen-lora" \
  --validation_prompt="drushyagen style, a mountain village" \
  --checkpointing_steps=500
```

Notes:
- If the script rejects an argument (e.g. `--rank`), your diffusers version differs:
  run `python train_text_to_image_lora.py --help` and adjust.
- Rule of thumb: ~100 steps per training image, 1000-2500 total. Too many
  steps overfits (every output looks like your training images).
- Download `drushyagen-lora/pytorch_lora_weights.safetensors` when done.

## Step 3 - Use it (local)
Copy the file to `models/drushyagen-lora/pytorch_lora_weights.safetensors`.
Then ask Claude to wire it into `app_sd15.py` (same way the LCM-LoRA is loaded),
and use `drushyagen style` in your prompts.

## Publishing
This is a derivative of SD 1.5 (CreativeML OpenRAIL-M). In the model card:
credit the base model, state the license, and describe your training data.
