"""compact_bf16 must not change a single bit of any vector.

Pure part: tiny modules with bf16-exact weights, always runs. Model part: the real EmbeddingGemma in fp32
vs compacted, documents and queries, single and batch (loads the model twice, ~20 s, offline). Skip the
model part with MEMORIA_SKIP_MODEL_TESTS=1.
"""

from tests import _env  # noqa: F401  (must be first)

import copy
import os
import unittest

import numpy as np
import torch
from torch import nn

from memoria.compact import compact_bf16


class ScaledEmbedding(nn.Embedding):  # same shape as Gemma's *TextScaledWordEmbedding
    def __init__(self, n, d, scale):
        super().__init__(n, d, padding_idx=0)
        self.embed_scale = nn.Buffer(torch.tensor(scale), persistent=False)

    def forward(self, ids):
        return super().forward(ids) * self.embed_scale.to(self.weight.dtype)


TextScaledWordEmbedding = type("TextScaledWordEmbedding", (ScaledEmbedding,), {})


def _bf16_exact(model: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    return model


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = TextScaledWordEmbedding(50, 16, 16 ** 0.5)
        self.lin = nn.Linear(16, 32)
        self.out = nn.Linear(32, 8, bias=False)
        self.norm = nn.LayerNorm(8)

    def forward(self, ids):
        return self.norm(self.out(torch.relu(self.lin(self.emb(ids))))).mean(1)


class CompactUnitTest(unittest.TestCase):
    def test_bit_identical_and_smaller(self):
        torch.manual_seed(0)
        ref = _bf16_exact(TinyNet()).eval()
        new = copy.deepcopy(ref)
        self.assertEqual(compact_bf16(copy.deepcopy(ref))["modules"], 1)  # default: embedding only
        stats = compact_bf16(new, linear=True)
        self.assertEqual(stats["modules"], 3)
        self.assertNotIn("weight", dict(new.lin.named_parameters()))
        self.assertEqual(new.lin.weight_bf16.dtype, torch.bfloat16)
        self.assertEqual(new.norm.weight.dtype, torch.float32)  # norms untouched
        self.assertEqual(new.lin.bias.dtype, torch.float32)
        ids = torch.randint(0, 50, (4, 7))
        with torch.no_grad():
            self.assertTrue(torch.equal(ref(ids), new(ids)))
        self.assertTrue(torch.equal(new.lin.weight, ref.lin.weight))  # fp32 view for outside readers

    def test_inexact_weight_stays_fp32(self):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(4, 4))  # random fp32: not bf16-exact
        self.assertEqual(compact_bf16(net, linear=True)["modules"], 0)
        self.assertIn("weight", dict(net[0].named_parameters()))


@unittest.skipIf(os.environ.get("MEMORIA_SKIP_MODEL_TESTS") == "1", "MEMORIA_SKIP_MODEL_TESTS=1")
class CompactModelTest(unittest.TestCase):
    DOCS = [
        "Alex prefiere uv sobre pip para proyectos de Python",
        "[Robin] Dirige el catálogo de Faroteca",
        "El servidor de correo corre como servicio de systemd",
        "El entorno de pruebas se apaga los fines de semana",
        "x " * 1500,  # truncation path
    ]
    QUERIES = ["qué gestor de paquetes usa Alex", "hola", "What GPU does Alex have?"]

    def test_vectors_bit_identical(self):
        from mem0.configs.embeddings.base import BaseEmbedderConfig

        from memoria import config
        from memoria.embedder import GemmaEmbedding

        def build(flag):
            os.environ["MEMORIA_EMBED_COMPACT"] = flag
            try:
                return GemmaEmbedding(BaseEmbedderConfig(**config.mem0_config()["embedder"]["config"]))
            finally:
                os.environ.pop("MEMORIA_EMBED_COMPACT", None)

        def run(e):
            return [np.asarray(v, dtype=np.float32) for v in (
                e.embed_batch(self.DOCS, "add"),
                [e.embed(t, "add") for t in self.DOCS],
                e.embed_batch(self.QUERIES, "search"),
                [e.embed(q, "search") for q in self.QUERIES],
            )]

        ref = run(build("0"))
        for flag, n in (("1", 1), ("all", 219)):
            e = build(flag)
            self.assertEqual(sum(type(m).__name__.startswith("Bf16") for m in e.model.modules()), n)
            for a, b in zip(ref, run(e)):
                self.assertEqual(a.tobytes(), b.tobytes(), flag)
            del e


if __name__ == "__main__":
    unittest.main()
