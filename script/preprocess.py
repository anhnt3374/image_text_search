"""Image preprocess pipeline — verbatim from crop.ipynb."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def detect_needs_bg_replace(pil_rgba: Image.Image) -> bool:
    """Return True when the image has substantial transparency that warrants
    flattening over a solid background before crop/embed."""
    rgba = np.array(pil_rgba.convert("RGBA"))
    alpha = rgba[:, :, 3].astype(np.float32)
    h, w = alpha.shape
    fg_mask = alpha > 5
    fg_count = int(fg_mask.sum())
    if fg_count < 20:
        return False
    transparent_ratio = float((~fg_mask).sum()) / max(h * w, 1)
    return transparent_ratio > 0.05


def composite_over_gray(pil_rgba: Image.Image, bg: tuple[int, int, int] = (127, 127, 127)) -> Image.Image:
    """Alpha-composite RGBA over a solid background (default gray 127,127,127)."""
    rgba = np.array(pil_rgba.convert("RGBA")).astype(np.float32)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4] / 255.0
    bg_arr = np.full_like(rgb, bg, dtype=np.float32)
    out = rgb * alpha + bg_arr * (1.0 - alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def crop_to_content_ignore_solid_bg(
    image,
    tolerance: int = 12,
    expand_px: int = 20,
    expand_ratio: float = 0.03,
) -> Image.Image:
    """Crop into the content area, ignoring a solid (mode-color) border.

    Returns the original image if no content is detected.
    """
    if isinstance(image, np.ndarray):
        arr = image
        pil_img = Image.fromarray(image.astype(np.uint8))
    else:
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

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    extra = max(expand_px, int(max(h, w) * expand_ratio))
    x1 = max(0, x1 - extra)
    y1 = max(0, y1 - extra)
    x2 = min(w - 1, x2 + extra)
    y2 = min(h - 1, y2 + extra)

    return pil_img.crop((x1, y1, x2 + 1, y2 + 1))


def enhance_after_crop(
    image: Image.Image,
    upscale: float = 1.4,
    contrast: float = 1.08,
    radius: float = 1.2,
    percent: int = 170,
    threshold: int = 2,
) -> Image.Image:
    """Light upscale + contrast bump + UnsharpMask. Sharpens after crop."""
    img = image.convert("RGB")
    if upscale > 1.0:
        w, h = img.size
        img = img.resize((int(w * upscale), int(h * upscale)), Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
    return img
