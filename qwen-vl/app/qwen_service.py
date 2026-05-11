"""Qwen3-VL image-query scoring service.

Loads `Qwen/Qwen3-VL-2B-Instruct-FP8` (FP8 weights, GPU-only by default) and
exposes a `score(query, images)` method that returns a float in [0, 1] per
image. The model is prompted to emit a decimal number; the response is parsed
defensively and clamped.
"""
from __future__ import annotations

import logging
import re

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .config import Settings

logger = logging.getLogger(__name__)


SCORE_PROMPT_TEMPLATE = """You are evaluating how well an image visually matches a search query.

Search query: "{query}"

Look at the image and consider: visible objects or people, scene and setting, colors and style, any text or logos in the image, and the overall theme. The image was already cropped to its content and may have a neutral gray background added in place of transparency.

Rate the match on a scale from 0.00 to 1.00:
- 1.00 = perfect match (the image clearly depicts what the query describes)
- 0.75 = strong match (most key elements present)
- 0.50 = partial match (some shared elements)
- 0.25 = weak match (loosely related)
- 0.00 = no match (unrelated)

Respond with ONLY a single decimal number between 0.00 and 1.00 (example: "0.72"). No explanation, no other text."""


_SCORE_RE = re.compile(r"(\d*\.?\d+)")


def parse_score(text: str) -> float:
    """Extract the first decimal number from `text` and clamp to [0, 1]."""
    m = _SCORE_RE.search(text or "")
    if not m:
        return 0.0
    try:
        v = float(m.group(1))
    except ValueError:
        return 0.0
    # Models sometimes emit "85" meaning 85% — interpret >1 conservatively.
    if v > 1.0 and v <= 10.0:
        v = v / 10.0
    elif v > 10.0 and v <= 100.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))


class QwenScoringService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = self._select_device()
        self.load_dtype = self._select_dtype()

        logger.info(
            "loading_model | model_id=%s device=%s dtype=%s",
            settings.model_id, self.device, self.load_dtype,
        )

        self.processor = AutoProcessor.from_pretrained(
            settings.model_id, revision=settings.model_revision,
        )
        # For compressed-tensors FP8 weights, the supported path is
        # device_map="cuda" (string, NOT "auto"). transformers itself prints
        # this hint as a runtime warning. "auto" routes through
        # `infer_auto_device_map` → `dispatch_model.to()` which fails on the
        # meta-tensor params of FP8 Linear layers; "cuda" goes through
        # `load_checkpoint_and_dispatch` and places weights directly during
        # load — no .to() on meta tensors.
        kwargs = {"revision": settings.model_revision}
        if self.load_dtype != "auto":
            kwargs["torch_dtype"] = self.load_dtype
        if self.device.type == "cuda":
            kwargs["device_map"] = "cuda"
        self.model = AutoModelForImageTextToText.from_pretrained(
            settings.model_id, **kwargs,
        )
        if self.device.type != "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()
        logger.info("model_ready | params=%s", _human_param_count(self.model))

    def _select_device(self) -> torch.device:
        pref = self.settings.device_pref
        cuda_ok = torch.cuda.is_available()
        if pref == "cuda":
            if not cuda_ok:
                raise RuntimeError("DEVICE_PREF=cuda but torch.cuda.is_available() is False")
            return torch.device("cuda")
        if pref == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if cuda_ok else "cpu")

    def _select_dtype(self):
        pref = self.settings.torch_dtype
        if pref == "auto":
            return "auto"  # let transformers/accelerate pick (FP8 weights stay packed)
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[pref]

    @torch.inference_mode()
    def score(self, query: str, images: list[Image.Image]) -> list[float]:
        """Return a list of [0,1] match scores, one per image."""
        prompt = SCORE_PROMPT_TEMPLATE.format(query=query)
        scores: list[float] = []
        for img in images:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }]
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)

            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.settings.max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )
            gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            scores.append(parse_score(text))
        return scores


def _human_param_count(model) -> str:
    try:
        n = sum(p.numel() for p in model.parameters())
    except Exception:
        return "?"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    return str(n)
