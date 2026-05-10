"""Unit tests for preprocess pipeline. Synthetic images, no network."""
from __future__ import annotations

import numpy as np
from PIL import Image

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocess import (
    detect_needs_bg_replace,
    composite_over_gray,
    crop_to_content_ignore_solid_bg,
    enhance_after_crop,
)


def _checkerboard_rgba(size: int = 64) -> Image.Image:
    """Half-transparent diagonal — triggers detect_needs_bg_replace."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = 200  # light gray content
    for y in range(size):
        for x in range(size):
            arr[y, x, 3] = 255 if x + y >= size - 1 else 0  # half transparent
    return Image.fromarray(arr, mode="RGBA")


def _opaque_rgba(size: int = 64) -> Image.Image:
    arr = np.full((size, size, 4), 200, dtype=np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def test_detect_needs_bg_replace_true_for_transparent():
    img = _checkerboard_rgba()
    assert detect_needs_bg_replace(img) is True


def test_detect_needs_bg_replace_false_for_opaque():
    img = _opaque_rgba()
    assert detect_needs_bg_replace(img) is False


def test_composite_over_gray_makes_transparent_pixels_gray():
    img = _checkerboard_rgba()
    out = composite_over_gray(img, bg=(127, 127, 127))
    arr = np.array(out)
    # Top-left corner: alpha=0 in input → should be (127,127,127)
    assert tuple(arr[0, 0]) == (127, 127, 127)
    # Bottom-right: alpha=255 → should keep original color (200,200,200)
    assert tuple(arr[-1, -1]) == (200, 200, 200)


def test_crop_to_content_ignore_solid_bg_finds_content_box():
    """White 200x200 with a black 40x40 square at (80,80). Crop should be larger
    than the content box (because of expand) but well smaller than the input."""
    arr = np.full((200, 200, 3), 255, dtype=np.uint8)
    arr[80:120, 80:120, :] = 0  # black square
    img = Image.fromarray(arr, mode="RGB")
    out = crop_to_content_ignore_solid_bg(img, tolerance=12, expand_px=10, expand_ratio=0.0)
    w, h = out.size
    # Content is 40x40, expand 10 each side → ~60x60. Allow margin.
    assert 50 <= w <= 80
    assert 50 <= h <= 80


def test_crop_returns_original_when_no_content():
    """All-uniform image → no content detected → returns original."""
    arr = np.full((100, 100, 3), 50, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    out = crop_to_content_ignore_solid_bg(img, tolerance=5, expand_px=5)
    assert out.size == (100, 100)


def test_enhance_after_crop_upscales():
    img = _opaque_rgba().convert("RGB")
    out = enhance_after_crop(img, upscale=2.0, contrast=1.0, radius=1.0, percent=100, threshold=2)
    assert out.size == (img.size[0] * 2, img.size[1] * 2)
