"""HPC-ColPali for vision-language embedding of document pages."""

import os
from pathlib import Path
from typing import Optional


class ColPaliEncoder:
    """Vision-language encoder using ColPali for document page embeddings."""

    def __init__(self, model_name: str = "vidore/colpali-v1.2", device: str = "cpu", batch_size: int = 4):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def _lazy_init(self):
        if self._model is not None:
            return
        try:
            from colpali import ColPaliModel
            from colpali.processor import ColPaliProcessor

            self._model = ColPaliModel.from_pretrained(self.model_name)
            self._model.eval()
            if self.device != "cpu":
                self._model = self._model.to(self.device)
            self._processor = ColPaliProcessor.from_pretrained(self.model_name)
        except ImportError:
            raise ImportError("colpali not installed. Run: pip install colpali torch transformers")

    def encode_page(self, image_path: str | Path) -> list[float]:
        """Encode a single page image into an embedding vector."""
        self._lazy_init()
        import torch
        from PIL import Image

        image = Image.open(str(image_path))
        inputs = self._processor(images=image, return_tensors="pt")
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().tolist()

        return embedding

    def encode_pages(self, image_paths: list[str | Path]) -> list[list[float]]:
        """Encode multiple page images in batches."""
        self._lazy_init()
        import torch
        from PIL import Image

        embeddings = []
        for i in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[i:i + self.batch_size]
            images = [Image.open(str(p)) for p in batch_paths]
            inputs = self._processor(images=images, return_tensors="pt", padding=True)
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().tolist()
                embeddings.extend(batch_emb)

        return embeddings

    def encode_with_mixed_precision(self, image_paths: list[str | Path]) -> list[list[float]]:
        """Encode using mixed precision for HPC optimization."""
        self._lazy_init()
        import torch
        from PIL import Image

        embeddings = []
        with torch.amp.autocast(device_type=self.device):
            for i in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[i:i + self.batch_size]
                images = [Image.open(str(p)) for p in batch_paths]
                inputs = self._processor(images=images, return_tensors="pt", padding=True)
                if self.device != "cpu":
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self._model(**inputs)
                    batch_emb = outputs.last_hidden_state.mean(dim=1).cpu().tolist()
                    embeddings.extend(batch_emb)

        return embeddings
