"""Recall algorithm on synthetic vectors (no model, no store)."""

from tests import _env  # noqa: F401  (must be first)

import unittest

import numpy as np

from memoria import recall as R

DIM = 64


def corpus(n=60, seed=7):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=DIM) for _ in range(n)]


def build(vecs, texts=None, scopes=None):
    idx = R.RecallIndex()
    idx.replace_all(
        (f"m{i}", (texts or {}).get(i, f"filler memory number {i}"), (scopes or {}).get(i, "alex"), v)
        for i, v in enumerate(vecs)
    )
    return idx


def z_of(idx, q, mid, scopes=frozenset({"alex", "shared"})):
    entries, matrix, _ = idx._view(scopes)
    cos = matrix @ R._unit(q)
    z = (cos - cos.mean()) / cos.std()
    return float(z[[e.id for e in entries].index(mid)])


class TextTests(unittest.TestCase):
    def test_fold_and_tokenize(self):
        self.assertEqual(R.fold("Migración Faroteca"), "migracion faroteca")
        toks = R.tokenize("¿Dónde está el repo de Faroteca? usa k8s-v1.2 y el a")
        self.assertIn("faroteca", toks)
        self.assertIn("k8s-v1.2", toks)
        self.assertIn("repo", toks)
        self.assertNotIn("el", toks)  # stopword
        self.assertNotIn("a", toks)  # < 2 chars

    def test_trivial(self):
        for msg in ("ok", "dale", "ok gracias", "como vas?", "¿Cómo vas?", "terminaste?", "listo!!",
                    "procede por favor", "retoma", "Gracias!", "", "ok, muchas gracias!", "Dale, procede entonces",
                    "¿y entonces, cómo vas?", "  ...!!!???   "):
            self.assertIsNotNone(R.trivial_reason(msg), msg)
        self.assertEqual(R.trivial_reason("hola"), "too_short")
        self.assertIsNone(R.trivial_reason("ok, ¿y la migración de Faroteca?"))
        self.assertIsNone(R.trivial_reason("¿qué decidimos sobre la migración de Faroteca?"))

    def test_overrides(self):
        cfg = R.RecallConfig().with_overrides({"z": "2", "k": 3.0, "unknown": 1, "z_rare": None})
        self.assertEqual((cfg.z, cfg.k, cfg.z_rare), (2.0, 3, 2.5))
        self.assertIsInstance(cfg.k, int)
        with self.assertRaises(ValueError):
            R.RecallConfig().with_overrides({"z": "high"})


class RecallTests(unittest.TestCase):
    def test_standout_is_injected_and_noise_is_not(self):
        vecs = corpus()
        idx = build(vecs)
        rng = np.random.default_rng(1)
        q = vecs[3] + 0.3 * rng.normal(size=DIM)
        hits = idx.recall(q, "something about the topic", frozenset({"alex", "shared"}))
        self.assertEqual([h.id for h in hits], ["m3"])
        self.assertEqual(hits[0].channel, "standout")
        self.assertGreaterEqual(hits[0].z, 3.0)
        # A random query stands out from nothing.
        self.assertEqual(idx.recall(rng.normal(size=DIM), "random words here", frozenset({"alex"})), [])

    def test_rare_term_lowers_the_bar(self):
        vecs = corpus()
        rng = np.random.default_rng(2)
        q = 0.32 * R._unit(vecs[5]) * np.linalg.norm(vecs[0]) + rng.normal(size=DIM)
        idx = build(vecs, texts={5: "[Alex] el cluster kubernetes vive en el sótano"})
        zt = z_of(idx, q, "m5")
        cfg = R.RecallConfig(z=zt + 0.5, z_rare=zt - 0.1)
        scopes = frozenset({"alex"})
        self.assertEqual(idx.recall(q, "how is the network going today", scopes, cfg), [])
        hits = idx.recall(q, "how is kubernetes going today", scopes, cfg)
        self.assertEqual([(h.id, h.channel) for h in hits], [("m5", "rare")])
        # Below z_rare even a rare term does not inject.
        cfg_hi = R.RecallConfig(z=zt + 0.5, z_rare=zt + 0.2)
        self.assertEqual(idx.recall(q, "how is kubernetes going today", scopes, cfg_hi), [])

    def test_common_term_is_not_rare(self):
        vecs = corpus()
        texts = {i: f"proyecto telescopio nota {i}" for i in range(13)}  # "telescopio" in 13 memories > max_df 12
        rng = np.random.default_rng(3)
        q = 0.32 * R._unit(vecs[5]) * np.linalg.norm(vecs[0]) + rng.normal(size=DIM)
        idx = build(vecs, texts=texts)
        zt = z_of(idx, q, "m5")
        cfg = R.RecallConfig(z=zt + 0.5, z_rare=zt - 0.1)
        self.assertEqual(idx.recall(q, "que paso con telescopio", frozenset({"alex"}), cfg), [])
        self.assertEqual(len(idx.recall(q, "que paso con telescopio", frozenset({"alex"}),
                                        R.RecallConfig(z=zt + 0.5, z_rare=zt - 0.1, max_df=13))), 1)

    def test_prefix_match_for_inflections(self):
        vecs = corpus()
        rng = np.random.default_rng(4)
        q = 0.32 * R._unit(vecs[8]) * np.linalg.norm(vecs[0]) + rng.normal(size=DIM)
        idx = build(vecs, texts={8: "La migración de pagos quedó para enero"})
        zt = z_of(idx, q, "m8")
        cfg = R.RecallConfig(z=zt + 0.5, z_rare=zt - 0.1)
        hits = idx.recall(q, "y las migraciones?", frozenset({"alex"}), cfg)  # "migraciones" not in corpus
        self.assertEqual([h.id for h in hits], ["m8"])
        # Tokens shorter than prefix_len never prefix-match.
        self.assertEqual(idx.recall(q, "y las migra?", frozenset({"alex"}), R.RecallConfig(
            z=zt + 0.5, z_rare=zt - 0.1, prefix_len=6)), [])

    def test_scope_filtering(self):
        vecs = corpus()
        # z needs a populated visible set: most of the corpus is shared, m3 is Robin's, m5 Alex's.
        scopes = {i: "shared" for i in range(len(vecs))} | {3: "robin", 5: "alex"}
        idx = build(vecs, scopes=scopes)
        q5 = vecs[5] + 0.3 * np.random.default_rng(6).normal(size=DIM)
        self.assertEqual([h.id for h in idx.recall(q5, "topic", R.visible_scopes("alex"))], ["m5"])
        self.assertEqual(idx.recall(q5, "topic", R.visible_scopes("robin")), [])
        rng = np.random.default_rng(5)
        q3 = vecs[3] + 0.3 * rng.normal(size=DIM)
        self.assertEqual(idx.recall(q3, "topic", R.visible_scopes("alex")), [])
        self.assertEqual([h.id for h in idx.recall(q3, "topic", R.visible_scopes("robin"))], ["m3"])
        q4 = vecs[4] + 0.3 * rng.normal(size=DIM)
        for viewer in R.viewers():
            self.assertEqual([h.id for h in idx.recall(q4, "topic", R.visible_scopes(viewer))], ["m4"])
        with self.assertRaises(ValueError):
            R.visible_scopes("stranger")

    def test_small_visible_set_uses_store_baseline(self):
        # Robin sees only 3 memories; z over those 3 could never reach 3.0, so the baseline is the store.
        vecs = corpus()
        scopes = {i: "alex" for i in range(len(vecs))} | {10: "robin", 11: "robin", 12: "shared"}
        idx = build(vecs, scopes=scopes)
        q = vecs[11] + 0.3 * np.random.default_rng(9).normal(size=DIM)
        self.assertEqual([h.id for h in idx.recall(q, "topic", R.visible_scopes("robin"))], ["m11"])
        # Statistics cross scopes, hits never do.
        q_m = vecs[20] + 0.3 * np.random.default_rng(9).normal(size=DIM)
        self.assertEqual(idx.recall(q_m, "topic", R.visible_scopes("robin")), [])

    def test_legacy_scope(self):
        self.assertEqual(R.scope_of({}), "alex")
        self.assertEqual(R.scope_of({"scope": "removed-person"}), "removed-person")  # visible to nobody
        self.assertEqual(R.scope_of({"scope": "shared"}), "shared")

    def test_cap_by_k_and_budget(self):
        hits = [R.Hit(f"h{i}", "x" * 500, 1 - i / 10, 4.0, "standout") for i in range(8)]
        self.assertEqual(len(R.cap(hits, R.RecallConfig(k=5, budget_chars=1200))), 2)
        self.assertEqual(len(R.cap(hits, R.RecallConfig(k=3, budget_chars=100000))), 3)
        # The first always fits, even over budget; a shorter later one may still fit.
        big = [R.Hit("a", "x" * 2000, 0.9, 4, "standout"), R.Hit("b", "x" * 3000, 0.8, 4, "standout"),
               R.Hit("c", "x" * 10, 0.7, 4, "standout")]
        self.assertEqual([h.id for h in R.cap(big, R.RecallConfig(budget_chars=1200))], ["a"])

    def test_nearest_dedupe(self):
        vecs = corpus()
        idx = build(vecs, scopes={2: "shared"})
        near = idx.nearest(vecs[2] * 3, frozenset({"shared"}), threshold=0.92)
        self.assertEqual(near[0].id, "m2")
        self.assertIsNone(idx.nearest(vecs[2], frozenset({"robin"}), threshold=0.92))
        self.assertIsNone(idx.nearest(np.ones(DIM), frozenset({"alex"}), threshold=0.99))

    def test_index_writes(self):
        idx = build(corpus(5))
        idx.upsert("m1", "nuevo texto", "shared", np.ones(DIM))
        self.assertEqual(idx.get("m1").scope, "shared")
        idx.remove("m1")
        self.assertIsNone(idx.get("m1"))
        self.assertEqual(len(idx), 4)
        self.assertEqual(build(corpus(1)).recall(np.ones(DIM), "anything at all", frozenset({"alex"})), [])


if __name__ == "__main__":
    unittest.main()
