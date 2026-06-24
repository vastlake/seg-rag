"""Download all real-model weights for Phase 8.

Usage:
    HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py
    python scripts/download_models.py --dry-run    # just print what would be downloaded
    python scripts/download_models.py --only qwen  # download a single model

After completion, ``configs/gpu.yaml`` paths should point at the
``models/<repo>__<name>`` directories created here.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Default to the Chinese HF mirror unless the user has already set one.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# Local download directory (matches paths in configs/gpu.yaml)
MODELS_DIR = ROOT / "models"

# (key, repo_id, approx_gb)
MODELS = [
    ("sam2", "facebook/sam2-hiera-large", 0.9),
    ("qwen", "Qwen/Qwen2.5-VL-7B-Instruct", 16.0),
    ("siglip", "google/siglip-base-patch16-384", 0.4),
    ("bge", "BAAI/bge-m3", 2.3),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download Seg-RAG real-model weights")
    p.add_argument("--dry-run", action="store_true", help="only print plan")
    p.add_argument(
        "--only",
        choices=[k for k, _, _ in MODELS],
        help="download only one model key",
    )
    p.add_argument(
        "--models-dir",
        default=str(MODELS_DIR),
        help="output directory (default: ./models)",
    )
    return p.parse_args()


def local_path(repo_id: str, models_dir: Path) -> Path:
    return models_dir / repo_id.replace("/", "__")


def main() -> int:
    args = parse_args()
    out_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [m for m in MODELS if not args.only or m[0] == args.only]

    total_gb = sum(g for _, _, g in targets)
    print(f"HF endpoint:  {os.environ.get('HF_ENDPOINT')}")
    print(f"Output dir:   {out_dir}")
    print(f"Models:       {len(targets)}  (~{total_gb:.1f} GB total)")
    for key, repo, gb in targets:
        dest = local_path(repo, out_dir)
        print(f"  - {key:8s} {repo:45s} ~{gb:.1f}GB -> {dest}")

    if args.dry_run:
        print("\n--dry-run: nothing downloaded.")
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        return 1

    for key, repo, gb in targets:
        dest = local_path(repo, out_dir)
        if dest.exists() and any(dest.iterdir()):
            print(f"\n[{key}] already present at {dest} (skip)")
            continue
        print(f"\n[{key}] downloading {repo} (~{gb:.1f} GB)...")
        snapshot_download(
            repo_id=repo,
            local_dir=str(dest),
            local_dir_use_symlinks=False,
        )
        print(f"[{key}] done -> {dest}")

    print("\nAll models ready. Next steps:")
    print("  export SEGRAG_CONFIG=configs/gpu.yaml")
    print("  export SEGRAG_STRICT_MODELS=1")
    print("  python scripts/dry_run_check.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
