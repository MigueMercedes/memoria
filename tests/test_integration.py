"""End to end: start `memoria-mcp --http` on a temp data dir + free port, round-trip the /v1 API.

Loads the real EmbeddingGemma from the local HF cache (~6 s, offline). Skip with MEMORIA_SKIP_MODEL_TESTS=1.
"""

from tests import _env  # noqa: F401  (must be first)

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

SRC = Path(__file__).resolve().parents[1] / "src"

FILLER = [
    "Alex prefiere uv sobre pip para proyectos de Python",
    "El servidor de correo corre como servicio de systemd",
    "Las ramas nuevas salen siempre de develop",
    "Los secretos viven en un gestor de claves, nunca en el repositorio",
    "La integración continua corre en cada pull request",
    "El editor preferido es Neovim con tema claro",
    "Los comentarios del código se escriben en inglés",
    "Las reuniones de planificación son los martes por la mañana",
    "El entorno de pruebas se apaga los fines de semana",
    "Las fotos del viaje a la montaña están en el disco externo",
    "La impresora de la oficina solo acepta papel A4",
    "Las pruebas locales usan contenedores para la caché",
    "Los nombres de los comandos nuevos van en inglés",
    "El portátil tiene 32 GB de RAM y no tiene GPU",
    "Robin prefiere los avisos por correo electrónico",
    "El blog personal se publica como sitio estático",
    "Los registros remotos se guardan treinta días",
    "Antes de borrar algo hay que pedir confirmación",
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipIf(os.environ.get("MEMORIA_SKIP_MODEL_TESTS") == "1", "MEMORIA_SKIP_MODEL_TESTS=1")
class HttpRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.data = tempfile.mkdtemp(prefix="memoria-it-")
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        env.update(MEMORIA_DATA_DIR=cls.data, MEMORIA_SECRETS_FILE="/dev/null", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(SRC), MEMORIA_AGENT="test", MEMORIA_PEOPLE="alex,robin")
        cls.log = open(Path(cls.data) / "server.log", "w")
        cls.proc = subprocess.Popen([sys.executable, "-m", "memoria.mcp_server", "--http", "--port", str(cls.port)],
                                    env=env, stdout=cls.log, stderr=subprocess.STDOUT)
        cls.http = httpx.Client(base_url=f"http://127.0.0.1:{cls.port}", timeout=60)
        deadline = time.time() + 180
        while True:
            try:
                if cls.http.get("/v1/health").json().get("ok"):
                    break
            except httpx.HTTPError:
                pass
            if cls.proc.poll() is not None or time.time() > deadline:
                cls.tearDownClass()
                raise RuntimeError("memoria server did not start; see its log in the test data dir")
            time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        cls.http.close()
        cls.proc.terminate()
        try:
            cls.proc.wait(20)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
        cls.log.close()
        import shutil

        shutil.rmtree(cls.data, ignore_errors=True)

    def post(self, path, **body):
        return self.http.post(path, json=body)

    def test_round_trip(self):
        for text in FILLER:
            self.assertEqual(self.post("/v1/add", text=text, author="alex").status_code, 200)
        target = self.post("/v1/add", text="[Alex] La base de datos de Brumario corre en Azure SQL, región norte",
                           author="alex").json()
        self.assertFalse(target["duplicate"])
        shared = self.post("/v1/add", text="[Robin] Faroteca factura a sus clientes con Adyen",
                           author="robin", scope="shared").json()

        # Dedupe (same scope) and the Robin -> alex scope ban.
        dup = self.post("/v1/add", text="[Alex] La base de datos de Brumario corre en Azure SQL, region norte",
                        author="alex").json()
        self.assertTrue(dup["duplicate"])
        self.assertEqual(dup["existing"]["id"], target["id"])
        self.assertEqual(self.post("/v1/add", text="x" * 20, author="robin", scope="alex").status_code, 403)

        # Recall: the relevant memory stands out; a trivial message is skipped.
        rec = self.post("/v1/recall", text="¿Dónde está alojada la base de datos de Brumario?", viewer="alex").json()
        self.assertIn(target["id"], [i["id"] for i in rec["items"]], rec)
        self.assertEqual(self.post("/v1/recall", text="ok, muchas gracias", viewer="alex").json()["skipped_reason"],
                         "trivial")
        # Robin never sees Alex's scope.
        rec_g = self.post("/v1/recall", text="¿Dónde está alojada la base de datos de Brumario?",
                          viewer="robin").json()
        self.assertNotIn(target["id"], [i["id"] for i in rec_g["items"]])

        # Search is viewer-scoped.
        ids_m = [i["id"] for i in self.post("/v1/search", query="Adyen Faroteca", viewer="alex").json()["items"]]
        self.assertIn(shared["id"], ids_m)
        ids_g = [i["id"] for i in self.post("/v1/search", query="Brumario Azure", viewer="robin").json()["items"]]
        self.assertNotIn(target["id"], ids_g)

        # Update re-embeds: the new wording is what recall finds.
        up = self.post("/v1/update", id=target["id"], text="La base de datos de Brumario migró a Cosmos DB").json()
        self.assertEqual(up["text"], "[Alex] La base de datos de Brumario migró a Cosmos DB")
        rec2 = self.post("/v1/recall", text="¿Brumario ya usa Cosmos DB?", viewer="alex").json()
        self.assertIn(target["id"], [i["id"] for i in rec2["items"]], rec2)

        # Forget.
        self.assertEqual(self.post("/v1/forget", id=target["id"], viewer="robin").status_code, 404)
        self.assertEqual(self.post("/v1/forget", id=target["id"]).json(), {"id": target["id"], "deleted": True})
        self.assertEqual(self.post("/v1/update", id=target["id"], text="x").status_code, 404)
        self.assertEqual(self.http.get("/v1/health").json()["memories"], len(FILLER) + 1)


if __name__ == "__main__":
    unittest.main()
