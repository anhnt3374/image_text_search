# tests/test_api.py
from __future__ import annotations

import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import Settings

class FakeEmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = type("D", (), {"type": "cpu"})()
        self.load_dtype = "torch.float32"

    @property
    def output_dimension(self) -> int:
        return 3

    def embed_texts(self, texts, walk_type="short", normalize=True):
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_images(self, images, normalize=True, max_num_patches=None):
        return [[0.4, 0.5, 0.6] for _ in images]

    @staticmethod
    def load_pil_images(files):
        images = []
        for content in files:
            images.append(Image.open(io.BytesIO(content)).convert("RGB"))
        return images


client = TestClient(create_app(service_factory=lambda settings: FakeEmbeddingService(settings)))


def test_text_embedding():
    response = client.post(
        "/embeddings/text",
        json={"texts": ["hello world"], "walk_type": "short", "normalize": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["dimension"] == 3
    assert body["embeddings"][0] == [0.1, 0.2, 0.3]


def test_image_embedding():
    image = Image.new("RGB", (32, 32), color=(255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post(
        "/embeddings/image",
        files={"files": ("red.png", buffer.getvalue(), "image/png")},
        data={"normalize": "true", "max_num_patches": "256"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["dimension"] == 3
    assert body["embeddings"][0] == [0.4, 0.5, 0.6]

