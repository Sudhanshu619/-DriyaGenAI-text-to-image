"""
Step 1: Prepare a training dataset for DrushyaGen LoRA.

Put your images in:      training/raw_images/
(optional) captions:     same name with .txt  (cat.jpg -> cat.txt)

Run:
    python training/prepare_dataset.py
    python training/prepare_dataset.py --trigger "drushyagen style" --size 512

Output:
    training/dataset/train/*.jpg
    training/dataset/train/metadata.jsonl     (what the diffusers trainer reads)

Only use images you own or that are licensed for training.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "raw_images"))
    ap.add_argument("--output", default=str(HERE / "dataset" / "train"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--trigger", default="drushyagen style",
                    help="phrase added to every caption; use it in prompts later")
    ap.add_argument("--default-caption", default="",
                    help="used when an image has no .txt caption")
    args = ap.parse_args()

    src, dst = Path(args.input), Path(args.output)
    src.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        print(f"No images found in {src}. Add your images there and run again.")
        return

    rows, skipped = [], 0
    for i, path in enumerate(files, 1):
        try:
            img = Image.open(path)
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:
            print(f"skip {path.name}: {e}")
            skipped += 1
            continue

        if min(img.size) < args.size:
            print(f"warning: {path.name} is small {img.size}, will be upscaled")

        # center-crop to square, then resize
        img = ImageOps.fit(img, (args.size, args.size), Image.LANCZOS)
        out_name = f"{i:04d}.jpg"
        img.save(dst / out_name, quality=95)

        cap_file = path.with_suffix(".txt")
        if cap_file.exists():
            caption = cap_file.read_text(encoding="utf-8").strip()
        else:
            caption = args.default_caption.strip()
        text = f"{args.trigger}, {caption}" if caption else args.trigger
        rows.append({"file_name": out_name, "text": text})

    with open(dst / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done: {len(rows)} images ready in {dst} ({skipped} skipped).")
    if len(rows) < 15:
        print("Tip: 20-100 good, consistent images give the best LoRA results.")
    if not any((p.with_suffix('.txt')).exists() for p in files):
        print("Tip: no captions found. Short captions per image improve results.")


if __name__ == "__main__":
    main()
