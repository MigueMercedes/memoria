"""MCP tool argument aliases and the /v1 JSON API routing (store replaced by a stub; no model)."""

from tests import _env  # noqa: F401  (must be first)

import asyncio
import unittest
from unittest import mock

from memoria import mcp_server as srv


class StubStore:
    def __init__(self):
        self.calls = []

    def add_literal(self, text, **kw):
        self.calls.append(("add_literal", text, kw))
        if kw.get("author") == "robin" and kw.get("scope") == "alex":
            raise PermissionError("robin cannot write scope 'alex'")
        return {"duplicate": False, "id": "id-1", "text": text, "scope": kw.get("scope") or kw["author"]}

    def add(self, text, **kw):
        self.calls.append(("add", text, kw))
        return [{"id": "id-2", "memory": text, "event": "ADD"}]

    def update(self, mid, **kw):
        self.calls.append(("update", mid, kw))
        if mid == "missing":
            raise LookupError("memory missing not found")
        return {"id": mid, "text": kw.get("text"), "scope": kw.get("scope") or "alex"}

    def recall(self, text, viewer, overrides):
        self.calls.append(("recall", text, viewer, overrides))
        return {"items": []}

    def search(self, query, **kw):
        self.calls.append(("search", query, kw))
        return []

    def delete(self, mid, **kw):
        self.calls.append(("delete", mid, kw))

    def list_all(self, **kw):
        self.calls.append(("list_all", kw))
        return [{"id": "a", "memory": "m", "scope": "alex"}]

    def index(self):
        return []


class AddArgsTests(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(srv.resolve_add_args(text="a")[0], "a")
        self.assertEqual(srv.resolve_add_args(content="b")[0], "b")
        self.assertEqual(srv.resolve_add_args(memory="c")[0], "c")
        text, opts = srv.resolve_add_args(arguments={"content": "d", "scope": "shared", "agent": None})
        self.assertEqual((text, opts), ("d", {"scope": "shared"}))
        with self.assertRaisesRegex(ValueError, "needs the memory text in `text`"):
            srv.resolve_add_args()
        with self.assertRaises(ValueError):
            srv.resolve_add_args(text="   ", arguments={"foo": 1})

    def test_tool_schema_makes_text_optional(self):
        tool = srv.mcp._tool_manager.get_tool("add_memory") if hasattr(srv.mcp, "_tool_manager") else None
        if tool is None:
            tools = asyncio.run(srv.mcp.list_tools())
            tool = next(t for t in tools if t.name == "add_memory")
            schema = tool.inputSchema if hasattr(tool, "inputSchema") else tool.input_schema
        else:
            schema = tool.parameters
        self.assertFalse(schema.get("required"))
        for key in ("text", "content", "memory", "arguments", "scope", "force"):
            self.assertIn(key, schema["properties"])
        names = {t.name for t in asyncio.run(srv.mcp.list_tools())}
        self.assertLessEqual({"add_memory", "update_memory", "search_memories", "delete_memory"}, names)

    def test_add_memory_defaults_to_literal(self):
        stub = StubStore()
        with mock.patch.object(srv, "_store", lambda: stub):
            srv.add_memory(content="Prefers uv")
            srv.add_memory(arguments={"memory": "Nested form", "infer": True})
            srv.add_memory(text="shared fact", scope="shared", force=True)
            srv.search_memories("q")
        self.assertEqual(stub.calls[0][:2], ("add_literal", "Prefers uv"))
        self.assertEqual(stub.calls[0][2]["author"], "alex")  # first configured person
        self.assertEqual(stub.calls[1][:2], ("add", "Nested form"))
        self.assertEqual((stub.calls[2][2]["scope"], stub.calls[2][2]["force"]), ("shared", True))
        self.assertEqual(stub.calls[3][2]["viewer"], "alex")

    def test_update_memory_tool(self):
        stub = StubStore()
        with mock.patch.object(srv, "_store", lambda: stub):
            self.assertEqual(srv.update_memory(memory_id="x1", text="new")["id"], "x1")
            with self.assertRaises(ValueError):
                srv.update_memory(text="new")


class ApiTests(unittest.TestCase):
    def setUp(self):
        from starlette.testclient import TestClient

        self.stub = StubStore()
        self.patch = mock.patch.object(srv, "_store", lambda: self.stub)
        self.patch.start()
        self.client = TestClient(srv.mcp.streamable_http_app(), base_url="http://127.0.0.1:8765",
                                 client=("127.0.0.1", 5555))

    def tearDown(self):
        self.patch.stop()

    def post(self, path, body, **kw):
        return self.client.post(path, json=body, **kw)

    def test_routes(self):
        self.assertEqual(self.client.get("/v1/health").json()["ok"], True)
        self.assertEqual(self.post("/v1/recall", {"text": "hola mundo largo", "viewer": "alex", "z": 2.8}).json(),
                         {"items": []})
        self.assertEqual(self.stub.calls[-1], ("recall", "hola mundo largo", "alex", {"z": 2.8}))
        self.assertEqual(self.post("/v1/add", {"content": "x", "author": "alex"}).json()["id"], "id-1")
        self.assertEqual(self.post("/v1/update", {"id": "a", "text": "t"}).status_code, 200)
        self.assertEqual(self.post("/v1/forget", {"id": "a", "viewer": "robin"}).json(),
                         {"id": "a", "deleted": True})
        self.assertEqual(self.post("/v1/search", {"query": "q", "viewer": "alex", "limit": 3}).json(), {"items": []})
        self.assertEqual(self.post("/v1/list", {"agent": "codex", "limit": 99999}).json()["items"][0]["id"], "a")
        self.assertEqual(self.stub.calls[-1], ("list_all", {"agent": "codex", "limit": 5000}))

    def test_errors(self):
        self.assertEqual(self.post("/v1/recall", {"viewer": "alex"}).status_code, 400)
        self.assertEqual(self.post("/v1/add", {"author": "alex"}).status_code, 400)
        self.assertEqual(self.post("/v1/add", {"text": "x", "author": "robin", "scope": "alex"}).status_code, 403)
        self.assertEqual(self.post("/v1/update", {"id": "missing", "text": "t"}).status_code, 404)
        self.assertEqual(self.client.post("/v1/add", content='{"text": "x", "author": "alex"}',
                                          headers={"content-type": "text/plain"}).status_code, 415)
        self.assertEqual(self.client.post("/v1/add", content="[1]",
                                          headers={"content-type": "application/json"}).status_code, 400)
        # DNS-rebinding style Host is refused.
        self.assertEqual(self.post("/v1/recall", {"text": "x", "viewer": "alex"},
                                   headers={"host": "evil.example:8765"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()
