"""Keep the embedder's big weights in bfloat16 and upcast them to float32 at use.

EmbeddingGemma 2 ships its weights in bf16; we load it in fp32 (fp16 overflows and loading straight
in bf16 changes the vectors, ~1e-5). Every fp32 weight is therefore an exact bf16 value, so storing
the `nn.Embedding` / `nn.Linear` weights back in bf16 loses nothing, and upcasting on use gives the
same fp32 tensors the fp32 model used: the math, and so every vector, is bit-for-bit identical. It
halves those weights' RAM. Norms, biases and buffers stay fp32 untouched.

- Embedding (default, ~270 MB saved, no latency cost): look up the rows in bf16, then upcast only
  those rows; this is exactly the fp32 lookup.
- Linear (`linear=True`, another ~270 MB): `F.linear(x, w_bf16.float(), bias)`. It upcasts every
  matrix on every call: measured +10-15 % recall latency and +22 % with 4 concurrent calls, so the
  service does not use it (MEMORIA_EMBED_COMPACT=all turns it on).
- A weight is only converted if its bf16 round trip is exact; otherwise it stays as it was.
- Thread-safe: no shared state is mutated during forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_BF16 = torch.bfloat16
_ATTR = "weight_bf16"


def _linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, getattr(self, _ATTR).float(), self.bias)


def _embedding_forward(self: nn.Embedding, ids: torch.Tensor) -> torch.Tensor:
    out = F.embedding(ids, getattr(self, _ATTR), self.padding_idx, self.max_norm, self.norm_type,
                      self.scale_grad_by_freq, self.sparse).float()
    scale = getattr(self, "embed_scale", None)
    if isinstance(scale, torch.Tensor):  # Gemma's *TextScaledWordEmbedding: out * embed_scale.to(fp32)
        out = out * scale.to(torch.float32)
    return out


def _weight(self) -> torch.Tensor:
    """Read-only fp32 view for code that touches `.weight` outside forward (not on the hot path)."""
    return getattr(self, _ATTR).float()


_classes: dict[type, type] = {}


def _compact_class(cls: type, forward) -> type:
    sub = _classes.get(cls)
    if sub is None:
        sub = type(f"Bf16{cls.__name__}", (cls,), {"forward": forward, "weight": property(_weight),
                                                   "__module__": __name__})
        _classes[cls] = sub
    return sub


def _bf16_exact(w: torch.Tensor, rows: int = 4096) -> bool:
    """True if every value survives fp32 -> bf16 -> fp32 unchanged. Chunked: a whole-tensor check
    would allocate another fp32 copy of the 537 MB embedding table during load."""
    flat = w.reshape(-1, w.shape[-1]) if w.dim() > 1 else w.reshape(1, -1)
    return all(torch.equal(c.to(_BF16).float(), c) for c in flat.split(rows))


def _supported(mod: nn.Module, linear: bool):
    cls = type(mod)
    if cls is nn.Linear and linear:
        return _linear_forward
    if cls is nn.Embedding:
        return _embedding_forward
    # Scaled embeddings (Gemma): forward is exactly `nn.Embedding.forward(ids) * embed_scale.to(weight.dtype)`.
    if isinstance(mod, nn.Embedding) and cls.__name__.endswith("TextScaledWordEmbedding"):
        return _embedding_forward
    return None


def compact_bf16(model: nn.Module, *, linear: bool = False) -> dict[str, int]:
    """Convert in place; returns {"modules": n, "params": n, "saved_bytes": n}."""
    stats = {"modules": 0, "params": 0, "saved_bytes": 0}
    for mod in list(model.modules()):
        forward = _supported(mod, linear)
        w = mod._parameters.get("weight") if forward else None
        if w is None or w.dtype != torch.float32:
            continue
        if not _bf16_exact(w.detach()):
            continue  # not an exact bf16 value: keep fp32, never change the math
        with torch.no_grad():
            half = w.detach().to(_BF16)
        del mod._parameters["weight"]
        mod.register_buffer(_ATTR, half, persistent=False)
        mod.__class__ = _compact_class(type(mod), forward)
        stats["modules"] += 1
        stats["params"] += half.numel()
        stats["saved_bytes"] += half.numel() * 2
    if stats["modules"]:
        _trim()
    return stats


def _trim() -> None:
    """Hand the freed fp32 heap chunks back to the OS (glibc keeps them otherwise)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
