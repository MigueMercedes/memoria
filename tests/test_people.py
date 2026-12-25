"""The people (and so the scopes) come from MEMORIA_PEOPLE, and the secrets path from MEMORIA_SECRETS_FILE."""

from tests import _env  # noqa: F401  (must be first)

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from memoria import config
from memoria import recall as R
from memoria import store
from tests.test_store import FakeMemory

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = ("ines", "tomas", "vera")


def fresh_config(**env):
    """Import memoria in a new process with only these MEMORIA_* variables."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("MEMORIA_")}
    code = ("import json; from memoria import config as c, recall as R; "
            "print(json.dumps([c.PEOPLE, R.scopes(), R.owner(), c.DEFAULT_USER, str(c.SECRETS_FILE)]))")
    return subprocess.run([sys.executable, "-c", code], env={**base, "PYTHONPATH": str(ROOT / "src"), **env},
                          capture_output=True, text=True)


class ParseTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(config.parse_people(" Ines, tomas,,vera "), CUSTOM)
        for bad in ("", " , ", "ines,ines", "ines,shared", "ines,a b", "../x"):
            with self.assertRaises(ValueError, msg=bad):
                config.parse_people(bad)

    def test_environment(self):
        people, scopes, owner, user, secrets = json.loads(fresh_config(HOME="/nonexistent").stdout)
        self.assertEqual((people, scopes, owner, user), (["owner"], ["owner", "shared"], "owner", "default"))
        self.assertEqual(secrets, "/nonexistent/.config/memoria/secrets.env")
        people, scopes, owner, user, secrets = json.loads(fresh_config(
            MEMORIA_PEOPLE="ines,tomas,vera", MEMORIA_USER="house", MEMORIA_SECRETS_FILE="/etc/x.env").stdout)
        self.assertEqual((tuple(people), owner, user, secrets), (CUSTOM, "ines", "house", "/etc/x.env"))
        self.assertEqual(scopes, [*CUSTOM, "shared"])
        bad = fresh_config(MEMORIA_PEOPLE="ines,shared")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("reserved", bad.stderr)


class CustomPeopleTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeMemory()
        for target, name, value in ((config, "PEOPLE", CUSTOM), (store, "memory", lambda: self.fake),
                                    (store, "_index_loaded", False), (store, "_index", R.RecallIndex())):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def seen(self, viewer):
        return {i["memory"] for i in store.search("nota", viewer=viewer)}

    def test_each_person_sees_their_own_scope_plus_shared(self):
        for name in CUSTOM:
            self.assertEqual(store.add_literal(f"nota privada de {name}", author=name, force=True)["scope"], name)
        store.add_literal("nota para todos", author="vera", scope="shared", force=True)
        for name in CUSTOM:
            self.assertEqual(self.seen(name), {f"nota privada de {name}", "nota para todos"})

    def test_owner_is_the_default_author(self):
        r = store.add_literal("nota sin autor")
        self.assertEqual((r["author"], r["scope"]), ("ines", "ines"))
        self.assertEqual(R.scope_of({}), "ines")

    def test_nobody_writes_into_another_scope_and_strangers_are_rejected(self):
        for writer in CUSTOM:
            for scope in set(CUSTOM) - {writer}:
                with self.assertRaises(PermissionError):
                    store.add_literal("nota ajena", author=writer, scope=scope)
        for call in (lambda: store.add_literal("nota", author="alex"), lambda: store.search("nota", viewer="alex"),
                     lambda: store.recall("una pregunta larga", viewer="alex"),
                     lambda: store.add_literal("nota", author="ines", scope="alex")):
            with self.assertRaises(ValueError):
                call()

    def test_removing_a_person_does_not_expose_their_memories(self):
        secret = store.add_literal("nota privada de vera", author="vera")
        with mock.patch.object(config, "PEOPLE", ("ines", "tomas")):
            store._index_loaded = False  # as after a restart with the new list
            self.assertEqual(store.index().get(secret["id"]).scope, "vera")
            for viewer in ("ines", "tomas"):
                self.assertEqual(self.seen(viewer), set())
                self.assertIsNone(store.index().nearest(np.ones(32), R.visible_scopes(viewer), threshold=-1))
                with self.assertRaises(store.NotFound):
                    store.delete(secret["id"], viewer=viewer)


if __name__ == "__main__":
    unittest.main()
