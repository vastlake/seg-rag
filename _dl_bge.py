"""Re-download BGE-M3 ignoring junk files that 403 on hf-mirror.com."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download
from pathlib import Path

DEST = Path("/root/autodl-tmp/seg-rag/models/BAAI__bge-m3")
DEST.mkdir(parents=True, exist_ok=True)

print(f"HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
print(f"dest        = {DEST}")
print("downloading BAAI/bge-m3 (skipping .DS_Store / imgs/* / *.gif)...")

snapshot_download(
    repo_id="BAAI/bge-m3",
    local_dir=str(DEST),
    ignore_patterns=[
        "**/.DS_Store",
        "imgs/*",          # huge demo images we don't need
        "*.gif",
        "*.png",
        "*.jpg",
        "**/long.jpg",
    ],
)
print("done.")
import subprocess
subprocess.run(["du", "-sh", str(DEST)])
