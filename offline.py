"""Offline adapters for the historical modules. No service or model startup."""
import hashlib
import logging
import re
import sys
from types import ModuleType
import numpy as np


def module(name, **bindings):
    fixture = ModuleType(name)
    vars(fixture).update(bindings)
    sys.modules[name] = fixture


class Vectors:
    """Deterministic feature hashing for fixtures, not a semantic model."""
    def embed_texts(self, texts, batch_size=32):
        result = np.zeros((len(texts), 1024), dtype=np.float32)
        for row, text in zip(result, texts):
            for token in re.findall(r"\w+", text.lower()):
                index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:2], "big")
                row[index % 1024] += 1
            row /= max(1, np.linalg.norm(row))
        return result

    def embed_news_items(self, items):
        return self.embed_texts([item["title"] for item in items])

    @staticmethod
    def cosine_similarity(left, right):
        return float(np.dot(left, right) / max(1e-12, np.linalg.norm(left) * np.linalg.norm(right)))


class Unavailable:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("No persistence in replay mode")


logger = logging.getLogger("offline")
logger.addHandler(logging.NullHandler())
for name in ("worker.log", "taranis_base_bot.log", "core.log"):
    module(name, logger=logger)
for name in ("Settings", "NewsItem", "User"):
    module("core.model." + ("news_item" if name == "NewsItem" else name.lower()), **{name: Unavailable})
module("story_clustering.embeddings_db", DatabaseEmbeddingService=Vectors)
module("story_clustering.embeddings", EmbeddingService=Vectors)
