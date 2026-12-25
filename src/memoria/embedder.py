"""EmbeddingGemma-aware embedder for mem0.

mem0's stock HuggingFace embedder encodes everything without a prompt.
EmbeddingGemma is trained with task prefixes, and retrieval is asymmetric:
queries get the "query" prompt, stored memories get the "document" prompt.
mem0 passes memory_action ("add" | "update" | "search") to embed(), so we
pick the prompt from it.
"""

from __future__ import annotations

import os

from mem0.embeddings.huggingface import HuggingFaceEmbedding

from memoria.compact import compact_bf16


class GemmaEmbedding(HuggingFaceEmbedding):
    def __init__(self, config=None):
        super().__init__(config)
        # Loaded in fp32 (identical math); keep the token embedding table in bf16 and upcast the
        # looked-up rows: same vectors bit for bit, ~270 MB less RSS, no latency cost (see compact.py).
        # MEMORIA_EMBED_COMPACT=0 keeps everything fp32; =all also compacts the Linear layers (slower).
        mode = os.environ.get("MEMORIA_EMBED_COMPACT", "1")
        if not self.config.huggingface_base_url and mode != "0":
            compact_bf16(self.model, linear=mode == "all")

    def _prompt(self, memory_action: str | None) -> str | None:
        prompts = getattr(self.model, "prompts", {}) or {}
        name = "query" if memory_action == "search" else "document"
        return name if name in prompts else None

    def _encode(self, texts, memory_action):
        return self.model.encode(
            texts,
            prompt_name=self._prompt(memory_action),
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

    def embed(self, text, memory_action=None):
        if self.config.huggingface_base_url:
            return super().embed(text, memory_action)
        return self._encode(text, memory_action)

    def embed_batch(self, texts, memory_action="add"):
        if not texts or self.config.huggingface_base_url:
            return super().embed_batch(texts, memory_action)
        return self._encode(list(texts), memory_action)
