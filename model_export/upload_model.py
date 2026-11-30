"""
Upload the built model folder to the Hugging Face Hub as a MODEL repo.

First log in once (token with "write" access from https://huggingface.co/settings/tokens):
    python -c "from huggingface_hub import login; login()"

Then:
    python model_export/upload_model.py --repo-id your-username/drushyagen-fast-v1

The repo is created PRIVATE. Check it on the website, then make it public in
Settings -> Change repo visibility (or pass --public).
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="your-username/model-name")
    ap.add_argument("--folder", default=str(HERE.parent / "models" / "drushyagen-fast-v1"))
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not (folder / "model_index.json").exists():
        raise SystemExit(f"{folder} has no model_index.json. Run build_model.py first.")
    if "your-username" in args.repo_id:
        raise SystemExit("Replace 'your-username' with your Hugging Face username.")

    api = HfApi()
    print(f"Logged in as: {api.whoami()['name']}")
    api.create_repo(args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    print(f"Uploading {folder} -> {args.repo_id} (about 2 GB, may take a while) ...")
    api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=str(folder),
                      commit_message="Upload DrushyaGen model")
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
