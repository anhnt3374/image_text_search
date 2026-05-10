# app/model_service.py
from __future__ import annotations

import io
import logging
from contextlib import nullcontext
from dataclasses import asdict

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer

from .config import Settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = self._select_device()
        self.load_dtype = self._select_dtype()

        logger.info(
            "loading_model | model_id=%s device=%s dtype=%s",
            settings.model_id,
            self.device,
            self.load_dtype,
        )

        # Model repo này đăng ký AutoModelForCausalLM -> Fgclip2Model.
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model_id,
            revision=settings.model_revision,
            trust_remote_code=True,   # bắt buộc cho custom code
            dtype=self.load_dtype,
            attn_implementation=settings.attn_implementation,
        )

        # Tokenizer và image processor là artifacts chuẩn của checkpoint.
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.model_id,
            revision=settings.model_revision,
        )
        self.image_processor = AutoImageProcessor.from_pretrained(
            settings.model_id,
            revision=settings.model_revision,
            backend="torchvision",    # ưu tiên backend nhanh hơn
        )

        self.model = self.model.to(self.device)
        self.model.eval()

    def _select_device(self) -> torch.device:
        pref = self.settings.device_pref
        cuda_ok = torch.cuda.is_available()

        if pref == "cuda":
            if not cuda_ok:
                raise RuntimeError("DEVICE_PREF=cuda nhưng torch.cuda.is_available() == False")
            return torch.device("cuda")

        if pref == "cpu":
            return torch.device("cpu")

        return torch.device("cuda" if cuda_ok else "cpu")

    def _select_dtype(self) -> torch.dtype:
        if self.device.type == "cuda":
            if self.settings.torch_dtype == "float32":
                return torch.float32
            return torch.float16  # thực tế nhất cho inference GPU phổ thông
        return torch.float32

    def _autocast_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        return torch.amp.autocast("cuda", dtype=torch.float16)

    def _move_batch(self, batch: dict) -> dict:
        non_blocking = self.device.type == "cuda"
        moved = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(self.device, non_blocking=non_blocking)
            else:
                moved[key] = value
        return moved

    def _validate_batch_size(self, count: int) -> None:
        if count < 1:
            raise ValueError("Batch rỗng.")
        if count > self.settings.max_batch_size:
            raise ValueError(
                f"Batch size {count} vượt MAX_BATCH_SIZE={self.settings.max_batch_size}."
            )

    def _text_max_length(self, walk_type: str) -> int:
        if walk_type == "short":
            return self.settings.text_max_length_short
        if walk_type == "long":
            return self.settings.text_max_length_long
        raise ValueError("walk_type chỉ hỗ trợ 'short' hoặc 'long' trong API này.")

    def embed_texts(
        self,
        texts: list[str],
        walk_type: str = "short",
        normalize: bool = True,
    ) -> list[list[float]]:
        self._validate_batch_size(len(texts))
        max_length = self._text_max_length(walk_type)

        # Theo FG-CLIP2 examples: dùng padding='max_length'
        batch = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch = self._move_batch(batch)

        with torch.inference_mode():
            with self._autocast_context():
                features = self.model.get_text_features(**batch, walk_type=walk_type)

        features = features.float()
        if normalize:
            features = F.normalize(features, p=2, dim=-1)

        return features.cpu().tolist()

    def embed_images(
        self,
        images: list[Image.Image],
        normalize: bool = True,
        max_num_patches: int | None = None,
    ) -> list[list[float]]:
        self._validate_batch_size(len(images))

        for i, image in enumerate(images):
            if image.mode != "RGB":
                images[i] = image.convert("RGB")

        batch = self.image_processor(
            images=images,
            max_num_patches=max_num_patches or self.settings.image_max_num_patches,
            return_tensors="pt",
        )
        batch = self._move_batch(batch)

        with torch.inference_mode():
            with self._autocast_context():
                features = self.model.get_image_features(**batch)

        features = features.float()
        if normalize:
            features = F.normalize(features, p=2, dim=-1)

        return features.cpu().tolist()

    @staticmethod
    def load_pil_images(files: list[bytes]) -> list[Image.Image]:
        images: list[Image.Image] = []
        for content in files:
            image = Image.open(io.BytesIO(content)).convert("RGB")
            images.append(image)
        return images

    @property
    def output_dimension(self) -> int:
        # text_config.projection_size = 768, nên embedding output là 768 chiều.
        return 768

