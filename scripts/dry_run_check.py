"""Pre-flight check before deploying to remote GPU.

Validates everything we can validate WITHOUT actually loading the models.
Run this on local machine before pushing to remote, and again on remote
before the first real ingestion run.

Checks:
  1. Selected config file parses
  2. All Phase-8 adapter modules import (catches typos / missing files)
  3. SEGRAG_STRICT_MODELS behavior is correct
  4. Model paths in gpu.yaml exist (when running on remote with weights)
  5. Database / Chroma persist dirs are writable
  6. Optional: torch.cuda.is_available() if checking on a GPU host

Exit codes:
  0 = all green
  1 = at least one check failed
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


class Result:
    def __init__(self):
        self.passed: list[str] = []
        self.failed: list[tuple[str, str]] = []
        self.warned: list[tuple[str, str]] = []

    def ok(self, name: str) -> None:
        self.passed.append(name)
        print(f"  {GREEN}✓{RESET} {name}")

    def fail(self, name: str, msg: str) -> None:
        self.failed.append((name, msg))
        print(f"  {RED}✗{RESET} {name}: {msg}")

    def warn(self, name: str, msg: str) -> None:
        self.warned.append((name, msg))
        print(f"  {YELLOW}!{RESET} {name}: {msg}")

    def summary(self) -> int:
        print()
        print(f"{GREEN}{len(self.passed)} passed{RESET}, "
              f"{YELLOW}{len(self.warned)} warnings{RESET}, "
              f"{RED}{len(self.failed)} failed{RESET}")
        return 0 if not self.failed else 1


def check_config(r: Result, config_path: str) -> object | None:
    print(f"\n[1/6] Config: {config_path}")
    if not Path(config_path).exists():
        r.fail("config file exists", config_path)
        return None
    try:
        from segrag.core.config import load_settings

        settings = load_settings(config_path)
        r.ok(f"parsed: segmenter={settings.models.segmenter} "
             f"captioner={settings.models.captioner} "
             f"text_embedder={settings.models.text_embedder} "
             f"answerer={settings.models.answerer}")
        return settings
    except Exception as e:
        r.fail("config parse", str(e))
        return None


def check_imports(r: Result, settings) -> None:
    print("\n[2/6] Phase-8 adapter modules import")

    modules = [
        ("segrag.segmentation.mock_segmenter", "MockSegmenter"),
        ("segrag.segmentation.sam_segmenter", "SAMSegmenter"),
        ("segrag.captioning.mock_captioner", "MockCaptioner"),
        ("segrag.captioning.qwen_vl_captioner", "QwenVLCaptioner"),
        ("segrag.embedding.mock_embedder", "MockTextEmbedder"),
        ("segrag.embedding.text_embedder", "SentenceTransformerEmbedder"),
        ("segrag.embedding.text_embedder", "BGEM3Embedder"),
        ("segrag.embedding.image_embedder", "SiglipImageEmbedder"),
        ("segrag.indexing.chroma_store", "ChromaVectorStore"),
        ("segrag.rag.mock_answerer", "MockAnswerer"),
        ("segrag.rag.qwen_answerer", "QwenAnswerer"),
    ]
    for module, cls in modules:
        try:
            mod = importlib.import_module(module)
            getattr(mod, cls)
            r.ok(f"{module}.{cls}")
        except Exception as e:
            r.fail(f"{module}.{cls}", str(e))


def check_strict_mode_works(r: Result) -> None:
    print("\n[3/6] Strict mode check")
    prev = os.environ.get("SEGRAG_STRICT_MODELS")
    os.environ["SEGRAG_STRICT_MODELS"] = "1"
    try:
        from segrag.factories import _is_strict, reset_factory_cache
        reset_factory_cache()
        if _is_strict():
            r.ok("SEGRAG_STRICT_MODELS=1 detected")
        else:
            r.fail("strict mode env var", "_is_strict() returned False")
    except Exception as e:
        r.fail("strict mode", str(e))
    finally:
        if prev is None:
            os.environ.pop("SEGRAG_STRICT_MODELS", None)
        else:
            os.environ["SEGRAG_STRICT_MODELS"] = prev


def check_model_paths(r: Result, settings) -> None:
    print("\n[4/6] Real-model weight paths (only if config selects real models)")
    paths_to_check: list[tuple[str, str]] = []
    if settings.models.segmenter == "sam2":
        ckpt = settings.models.segmenter_config.get("checkpoint")
        if ckpt:
            paths_to_check.append(("sam2 checkpoint", ckpt))
    if settings.models.captioner in {"qwen", "qwen_vl", "qwen2_5_vl"}:
        path = settings.models.captioner_config.get("model_path")
        if path:
            paths_to_check.append(("qwen2.5-vl model dir", path))
    if settings.models.text_embedder in {"bge_m3", "bge", "flag"}:
        path = settings.models.text_embedder_config.get("model_path")
        if path:
            paths_to_check.append(("bge-m3 model dir", path))
    if settings.models.image_embedder in {"siglip", "clip"}:
        path = settings.models.image_embedder_config.get("model_path")
        if path:
            paths_to_check.append(("siglip model dir", path))

    if not paths_to_check:
        r.warn("model paths", "config uses mock adapters — skipping path check")
        return

    for name, p in paths_to_check:
        if Path(p).exists():
            r.ok(f"{name}: {p}")
        else:
            r.fail(name, f"missing: {p}  — run scripts/download_models.py")


def check_storage(r: Result, settings) -> None:
    print("\n[5/6] Storage paths writable")
    paths = settings.paths
    paths.ensure()
    for d in (paths.images_dir, paths.thumbnails_dir, paths.masks_dir,
              paths.crops_dir, paths.indexes_dir, paths.db_dir, paths.eval_dir):
        try:
            test = d / ".write_test"
            test.write_text("ok")
            test.unlink()
            r.ok(f"writable: {d}")
        except Exception as e:
            r.fail(f"writable: {d}", str(e))


def check_gpu(r: Result, args) -> None:
    print("\n[6/6] GPU availability")
    if not args.check_gpu:
        r.warn("gpu", "skipped (use --check-gpu on a GPU host)")
        return
    try:
        import torch
    except ImportError:
        r.fail("torch", "not installed")
        return
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        r.ok(f"CUDA OK: {n} device(s), {name}, {mem_gb:.1f}GB")
    else:
        r.fail("cuda", "torch.cuda.is_available() == False")


def main() -> int:
    parser = argparse.ArgumentParser(description="Seg-RAG pre-flight check")
    parser.add_argument(
        "--config",
        default=os.environ.get("SEGRAG_CONFIG", "configs/default.yaml"),
        help="config file to validate",
    )
    parser.add_argument(
        "--check-gpu",
        action="store_true",
        help="also verify torch.cuda.is_available() (run on GPU host)",
    )
    args = parser.parse_args()

    print("Seg-RAG pre-flight check")
    print(f"  ROOT: {ROOT}")
    print(f"  CONFIG: {args.config}")

    r = Result()

    settings = check_config(r, args.config)
    if settings is None:
        return r.summary()

    check_imports(r, settings)
    check_strict_mode_works(r)
    check_model_paths(r, settings)
    check_storage(r, settings)
    check_gpu(r, args)

    return r.summary()


if __name__ == "__main__":
    raise SystemExit(main())
