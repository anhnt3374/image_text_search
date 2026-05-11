"""Image preprocessing pipeline ported from `notebook/crop.ipynb`.

Loads (URL or bytes) -> optional gray-bg composite (if image is transparent) ->
crop away solid borders -> mild upscale + UnsharpMask -> RGB.

Mirrored from `notebook/florence_metadata.ipynb` so the scoring service sees
the same images Florence saw during metadata extraction.
"""
from __future__ import annotations

import io
import logging

import httpx
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


def _detect_transparent(pil_rgba: Image.Image) -> bool:
    rgba = np.array(pil_rgba.convert("RGBA"))
    alpha = rgba[:, :, 3].astype(np.float32)
    h, w = alpha.shape
    fg_mask = alpha > 5
    if int(fg_mask.sum()) < 20:
        return False
    transparent_ratio = float((~fg_mask).sum()) / max(h * w, 1)
    return transparent_ratio > 0.05


def _composite_gray_bg(pil_rgba: Image.Image, bg=(127, 127, 127)) -> Image.Image:
    rgba = np.array(pil_rgba.convert("RGBA")).astype(np.float32)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4] / 255.0
    bg_arr = np.full_like(rgb, bg, dtype=np.float32)
    out = rgb * alpha + bg_arr * (1.0 - alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _crop_to_content(
    image: Image.Image,
    tolerance: int = 15,
    expand_px: int = 24,
    expand_ratio: float = 0.03,
) -> Image.Image:
    pil_img = image.convert("RGB")
    arr = np.array(pil_img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return pil_img

    border_pixels = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    unique, counts = np.unique(border_pixels.reshape(-1, 3), axis=0, return_counts=True)
    bg_color = unique[np.argmax(counts)].astype(np.int16)

    diff = np.abs(arr.astype(np.int16) - bg_color)
    content_mask = np.any(diff > tolerance, axis=-1)
    ys, xs = np.where(content_mask)
    if len(xs) == 0 or len(ys) == 0:
        return pil_img

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    extra = max(expand_px, int(max(h, w) * expand_ratio))
    x1 = max(0, x1 - extra)
    y1 = max(0, y1 - extra)
    x2 = min(w - 1, x2 + extra)
    y2 = min(h - 1, y2 + extra)
    return pil_img.crop((x1, y1, x2 + 1, y2 + 1))


def _enhance(
    image: Image.Image,
    upscale: float = 1.5,
    contrast: float = 1.1,
    radius: float = 1.2,
    percent: int = 180,
    threshold: int = 2,
) -> Image.Image:
    img = image.convert("RGB")
    if upscale > 1.0:
        w, h = img.size
        img = img.resize((int(w * upscale), int(h * upscale)), Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
    return img


def _downscale_max_side(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def fetch_and_preprocess(
    url: str,
    timeout: float = 30.0,
    max_side: int = 768,
) -> Image.Image:
    """Download `url`, run the crop/bg/sharpen pipeline, return an RGB PIL image."""
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        raw = Image.open(io.BytesIO(resp.content)).convert("RGBA")

    composed = _composite_gray_bg(raw) if _detect_transparent(raw) else raw
    cropped = _crop_to_content(composed)
    sharpened = _enhance(cropped)
    final = _downscale_max_side(sharpened.convert("RGB"), max_side)
    return final
