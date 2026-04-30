"""
utils/embeddings.py — CLIP embedding computation and image loading utilities.

Supports CPU and GPU. Handles batching, error recovery, and caching.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Device helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Image discovery
# ─────────────────────────────────────────────────────────────────────────────

_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp",
    ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF", ".TIF", ".WEBP",
}


def load_images_from_directory(dataset_path: str, max_images: int = 0) -> List[str]:
    """
    Recursively discover all image files under *dataset_path*.

    Args:
        dataset_path: Root directory to search.
        max_images: Cap on returned paths (0 = unlimited).

    Returns:
        Sorted list of absolute image path strings.
    """
    root = Path(dataset_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    paths: List[Path] = []
    for p in root.rglob("*"):
        if p.suffix in _IMAGE_EXTENSIONS and p.is_file():
            paths.append(p)

    paths.sort()

    if not paths:
        raise ValueError(f"No image files found under: {root}")

    if max_images and max_images > 0:
        paths = paths[:max_images]

    logger.info(f"Discovered {len(paths)} images in {root}")
    return [str(p) for p in paths]


# ─────────────────────────────────────────────────────────────────────────────
# CLIP embeddings
# ─────────────────────────────────────────────────────────────────────────────

_clip_model_cache: dict = {}


def _get_clip(device: str):
    """Load and cache the CLIP model + processor."""
    if device not in _clip_model_cache:
        from transformers import CLIPModel, CLIPProcessor
        logger.info(f"Loading CLIP model on {device} …")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = model.to(device)
        model.eval()
        _clip_model_cache[device] = (model, processor)
        logger.info("CLIP model loaded and cached.")
    return _clip_model_cache[device]


def compute_clip_embeddings(
    image_paths: List[str],
    batch_size: int = 32,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute L2-normalised CLIP image embeddings.

    Args:
        image_paths: List of image file paths.
        batch_size: Images per forward pass.
        device: "cuda" or "cpu". Auto-detected if None.

    Returns:
        (embeddings, valid_paths):
            embeddings  — np.ndarray of shape [N_valid, 512]
            valid_paths — paths for which embeddings were computed
    """
    import torch
    from PIL import Image

    if device is None:
        device = get_device()

    model, processor = _get_clip(device)

    all_embeddings: List[np.ndarray] = []
    valid_paths: List[str] = []

    for batch_start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[batch_start : batch_start + batch_size]
        images, good_paths = [], []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                images.append(img)
                good_paths.append(p)
            except Exception as exc:
                logger.warning(f"Skipping unreadable image [{p}]: {exc}")

        if not images:
            continue

        try:
            inputs = processor(
                images=images, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                features = model.get_image_features(**inputs)
                features = features / features.norm(dim=-1, keepdim=True)
            all_embeddings.append(features.cpu().numpy())
            valid_paths.extend(good_paths)
        except Exception as exc:
            logger.error(
                f"Embedding failed for batch starting at index {batch_start}: {exc}"
            )

        if (batch_start // batch_size) % 5 == 0:
            pct = min(100, int(100 * batch_start / len(image_paths)))
            logger.info(f"Embedding progress: {pct}% ({batch_start}/{len(image_paths)})")

    if not all_embeddings:
        raise RuntimeError("No embeddings computed — check that images are readable.")

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    logger.info(
        f"Embeddings computed: shape={embeddings.shape}, "
        f"valid={len(valid_paths)}/{len(image_paths)}"
    )
    return embeddings, valid_paths
