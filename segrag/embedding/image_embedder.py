"""SigLIP image embedder (real-model adapter, GPU)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np

from segrag.core.exceptions import EmbeddingError
from segrag.core.logging import get_logger

_log = get_logger("segrag.embedding.siglip")


class SiglipImageEmbedder:
    _model: ClassVar = None
    _processor: ClassVar = None
    _model_path: ClassVar[str | None] = None

    def __init__(
        self,
        model_path: str = "models/google__siglip-base-patch16-384",
        device: str = "cuda",
        batch_size: int = 8,
        **_ignored,
    ):
        if not Path(model_path).exists():
            raise EmbeddingError(
                f"SigLIP model path not found: {model_path}. "
                f"Run scripts/download_models.py first."
            )
        self._device = device
        self._batch_size = batch_size
        if (
            SiglipImageEmbedder._model is None
            or SiglipImageEmbedder._model_path != model_path
        ):
            self._load(model_path, device)

    def _load(self, model_path: str, device: str) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:
            raise EmbeddingError(
                "transformers/torch not installed (see requirements-gpu.txt)"
            ) from e

        _log.info("siglip.load.start", path=model_path, device=device)
        SiglipImageEmbedder._model = (
            AutoModel.from_pretrained(model_path, torch_dtype=torch.float16)
            .to(device)
            .eval()
        )
        SiglipImageEmbedder._processor = AutoProcessor.from_pretrained(model_path)
        SiglipImageEmbedder._model_path = model_path
        _log.info("siglip.load.done")

    @property
    def dim(self) -> int:
        return int(SiglipImageEmbedder._model.config.vision_config.hidden_size)

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, 768), dtype=np.float32)

        try:
            import torch
            from PIL import Image
        except ImportError as e:
            raise EmbeddingError("torch / PIL required") from e

        all_feats: list[np.ndarray] = []
        for i in range(0, len(image_paths), self._batch_size):
            batch_paths = image_paths[i : i + self._batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = SiglipImageEmbedder._processor(
                images=images, return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                feats = SiglipImageEmbedder._model.get_image_features(**inputs)
                # Some transformers versions return a tensor, others wrap it in
                # BaseModelOutputWithPooling. Unwrap defensively.
                if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
                    feats = feats.image_embeds
                elif hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                    feats = feats.pooler_output
                elif hasattr(feats, "last_hidden_state"):
                    feats = feats.last_hidden_state[:, 0]
                feats = feats / feats.norm(dim=-1, keepdim=True)
            all_feats.append(feats.detach().cpu().float().numpy())
        return np.concatenate(all_feats, axis=0)
