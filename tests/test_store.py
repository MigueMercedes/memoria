"""store.py scope rules, dedupe, update and recall against an in-memory fake of mem0 (no model)."""

from tests import _env  # noqa: F401  (must be first)

import hashlib
import unittest
import uuid
from types import SimpleNamespace
from unittest import mock

import numpy as np

from memoria import config
from memoria import recall as R
from memoria import store

DIM = 32


def embed_text(text: str) -> list[float]:
    """Bag of words: each folded token adds a fixed random vector, so shared words mean similar vectors."""
    v = np.zeros(DIM)
    for tok in R.TOKEN_RE.findall(R.fold(text)):
        seed = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
        v += np.random.default_rng(seed).normal(size=DIM)
    n = np.linalg.norm(v)
    return list(v / n) if n else list(v)


class FakeClient:
    def __init__(self):
        self.points: dict[str, SimpleNamespace] = {}

    def scroll(self, collection_name, limit, offset=None, with_payload=True, with_vectors=False):
        pts = list(self.points.values())
        start = offset or 0
        nxt = start + limit if start + limit < len(pts) else None
        return pts[start:start + limit], nxt

    def retrieve(self, collection_name, ids, with_payload=True, with_vectors=False):
        return [self.points[i] for i in ids if i in self.points]


class FakeMemory:
    def __init__(self):
        self.vector_store = SimpleNamespace(client=FakeClient(), collection_name="memoria")
        self.vector_store.get = lambda vector_id: self.vector_store.client.points.get(vector_id)
        self.embedding_model = SimpleNamespace(embed=lambda text, action=None: embed_text(text))
        self.embed_calls = 0

    def add(self, messages, user_id, metadata=None, infer=True):
        assert infer is False, "tests never call the LLM"
        text = messages[0]["content"]
        mid = str(uuid.uuid4())
        payload = {**(metadata or {}), "data": text, "user_id": user_id}
        self.vector_store.client.points[mid] = SimpleNamespace(id=mid, payload=payload, vector={"": embed_text(text)})
        return {"results": [{"id": mid, "memory": text, "event": "ADD"}]}

    def update(self, memory_id, text=None, metadata=None):
        p = self.vector_store.client.points[memory_id]
        if text is not None:
            p.payload["data"] = text
            p.vector = {"": embed_text(text)}
        if metadata:
            p.payload.update(metadata)

    def delete(self, memory_id):
        del self.vector_store.client.points[memory_id]

    def search(self, query, top_k, filters):
        q = np.asarray(embed_text(query))
        res = []
        for p in self.vector_store.client.points.values():
            if p.payload.get("user_id") != filters["user_id"]:
                continue
            meta = {k: v for k, v in p.payload.items() if k not in ("data", "user_id")}
            res.append({"id": p.id, "memory": p.payload["data"], "metadata": meta,
                        "score": float(q @ np.asarray(p.vector[""]))})
        res.sort(key=lambda r: r["score"], reverse=True)
        return {"results": res[:top_k]}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeMemory()
        self._orig = store.memory
        store.memory = lambda: self.fake
        store._index_loaded = False

    def tearDown(self):
        store.memory = self._orig
        store._index_loaded = False

    def legacy(self, text):
        """A memory written before scopes existed (no scope/author)."""
        mid = str(uuid.uuid4())
        self.fake.vector_store.client.points[mid] = SimpleNamespace(
            id=mid, payload={"data": text, "user_id": config.DEFAULT_USER, "agent": "claude-code"}, vector={"": embed_text(text)})
        return mid

    def test_setup_loads_the_bm25_model_and_reports_a_failure(self):
        with mock.patch("fastembed.SparseTextEmbedding") as bm25:
            self.assertEqual(store.setup()["bm25_model"], "Qdrant/bm25")
            bm25.assert_called_once_with(model_name="Qdrant/bm25")
        with mock.patch("fastembed.SparseTextEmbedding", side_effect=ValueError("no network")):
            with self.assertRaises(ValueError):
                store.setup()

    def test_literal_add_metadata_and_default_scopes(self):
        r = store.add_literal("[Alex] prefiere uv sobre pip", author="alex", agent="codex")
        self.assertEqual((r["duplicate"], r["scope"], r["author"]), (False, "alex", "alex"))
        payload = self.fake.vector_store.client.points[r["id"]].payload
        self.assertEqual(payload["data"], "[Alex] prefiere uv sobre pip")  # verbatim
        self.assertEqual((payload["scope"], payload["author"], payload["agent"]), ("alex", "alex", "codex"))
        g = store.add_literal("[Robin] le gusta el cafe sin azucar", author="robin")
        self.assertEqual(g["scope"], "robin")

    def test_robin_cannot_write_alex_scope(self):
        with self.assertRaises(PermissionError):
            store.add_literal("algo privado de alex", author="robin", scope="alex")
        with self.assertRaises(ValueError):
            store.add_literal("x y z", author="nobody")
        with self.assertRaises(ValueError):
            store.add_literal("   ", author="alex")

    def test_dedupe_same_scope_only(self):
        a = store.add_literal("El servidor de staging se apaga los viernes", author="alex")
        dup = store.add_literal("el servidor de staging se apaga los viernes", author="alex")
        self.assertEqual(dup, {"duplicate": True, "existing": {"id": a["id"], "text": a["text"],
                                                               "score": dup["existing"]["score"]}})
        self.assertGreaterEqual(dup["existing"]["score"], 0.92)
        # Same text in another scope is not a duplicate; force bypasses the check.
        self.assertFalse(store.add_literal("El servidor de staging se apaga los viernes", author="alex",
                                           scope="shared")["duplicate"])
        self.assertFalse(store.add_literal("El servidor de staging se apaga los viernes", author="alex",
                                           force=True)["duplicate"])
        # Legacy memories (no scope) dedupe as scope "alex".
        self.legacy("Usa tmux como multiplexor de terminal")
        store._index_loaded = False
        self.assertTrue(store.add_literal("usa tmux como multiplexor de terminal", author="alex")["duplicate"])

    def test_update_text_scope_and_prefix(self):
        a = store.add_literal("[Robin] Faroteca factura en pesos", author="robin", scope="shared")
        out = store.update(a["id"], text="Faroteca factura en dólares")
        self.assertEqual(out["text"], "[Robin] Faroteca factura en dólares")  # old prefix kept
        self.assertEqual(self.fake.vector_store.client.points[a["id"]].payload["author"], "robin")
        out = store.update(a["id"], scope="robin", viewer="robin")
        self.assertEqual(out["scope"], "robin")
        self.assertEqual(store.index().get(a["id"]).scope, "robin")
        # Alex no longer sees it; Robin may not move anything into Alex's scope.
        with self.assertRaises(store.NotFound):
            store.update(a["id"], text="x", viewer="alex")
        with self.assertRaises(PermissionError):
            store.update(a["id"], scope="alex", viewer="robin")
        with self.assertRaises(ValueError):
            store.update(a["id"])
        with self.assertRaises(store.NotFound):
            store.update("not-a-real-id", text="x")

    def test_search_viewer_scoping(self):
        self.legacy("Alex usa Nimbo para su blog")
        store.add_literal("[Robin] Nimbo lo usa Faroteca", author="robin", scope="shared")
        store.add_literal("[Robin] su clave de Nimbo la tiene ella", author="robin")
        seen = lambda viewer: {i["memory"] for i in store.search("Nimbo", viewer=viewer, limit=8)}  # noqa: E731
        self.assertEqual(seen("alex"), {"Alex usa Nimbo para su blog", "[Robin] Nimbo lo usa Faroteca"})
        self.assertEqual(seen("robin"), {"[Robin] Nimbo lo usa Faroteca",
                                             "[Robin] su clave de Nimbo la tiene ella"})
        self.assertEqual(len(store.search("Nimbo", limit=8)), 3)  # no viewer: legacy behaviour
        with self.assertRaises(ValueError):
            store.search("x", viewer="stranger")

    def test_forget_respects_viewer(self):
        g = store.add_literal("[Robin] algo suyo", author="robin")
        with self.assertRaises(store.NotFound):
            store.delete(g["id"], viewer="alex")
        store.delete(g["id"], viewer="robin")
        self.assertNotIn(g["id"], self.fake.vector_store.client.points)
        self.assertIsNone(store.index().get(g["id"]))
        with self.assertRaises(store.NotFound):
            store.delete(g["id"])

    def test_recall_skips_trivial_and_finds_standout(self):
        for i in range(40):
            self.legacy(f"nota de relleno numero {i} sobre temas varios {i * 7}")
        target = store.add_literal("[Alex] la base de datos de Brumario corre en Azure SQL", author="alex")
        self.assertEqual(store.recall("ok, muchas gracias!!", viewer="alex"),
                         {"items": [], "skipped_reason": "trivial"})
        self.assertEqual(store.recall("hola", viewer="alex")["skipped_reason"], "too_short")
        res = store.recall("donde corre la base de datos de Brumario?", viewer="alex")
        self.assertEqual([i["id"] for i in res["items"]], [target["id"]])
        self.assertEqual(set(res["items"][0]), {"id", "text", "score", "z", "channel"})
        self.assertEqual(store.recall("donde corre la base de datos de Brumario?", viewer="robin")["items"], [])
        with self.assertRaises(ValueError):
            store.recall("donde corre la base de datos?", viewer="nobody")


if __name__ == "__main__":
    unittest.main()
