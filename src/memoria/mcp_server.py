"""MCP server (stdio or streamable HTTP) plus, in HTTP mode, a small JSON API.

Run:
  memoria-mcp                      stdio transport; each client spawns its own process
  memoria-mcp --http [--port 8765] one shared process on 127.0.0.1 (streamable HTTP + /v1/* JSON API)

Qdrant local mode allows ONE process per data dir, and each process holds the
embedding model (~2 GB RAM). Use stdio for a single client; use --http when
several agents (Claude Code sessions, Codex, ...) must share the store.
The /v1/* API lives in the same process for the same reason.
Needs ANTHROPIC_API_KEY in its environment only for add_memory(infer=True).
"""

from __future__ import annotations

import os
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

from memoria import config  # light: no torch, no mem0

AGENT = os.environ.get("MEMORIA_AGENT")  # default tag for memories written through this server

mcp = MCPServer(
    "memoria",
    instructions=(
        "Long-term memory shared by the user's coding agents. "
        "search_memories before answering questions about their preferences, setup, projects or past decisions. "
        "add_memory only for durable facts (preferences, decisions, conventions, environment), never secrets; "
        "update_memory instead of adding a near-duplicate. "
        f"People (each one is a viewer and a private scope): {', '.join(config.PEOPLE)}; "
        f"{config.PEOPLE[0]} is the default. Scope {config.SHARED!r} is visible to everybody."
    ),
)

_TEXT_KEYS = ("text", "content", "memory")


def resolve_add_args(text: str | None = None, content: str | None = None, memory: str | None = None,
                     arguments: dict | None = None, **extra: Any) -> tuple[str, dict]:
    """The memory text from whichever key the agent used (text | content | memory, or nested under
    ``arguments``), plus the other options found in ``arguments``. ValueError when there is none."""
    nested = arguments if isinstance(arguments, dict) else {}
    for value in (text, content, memory, *(nested.get(k) for k in _TEXT_KEYS)):
        if isinstance(value, str) and value.strip():
            opts = {k: v for k, v in nested.items() if k not in _TEXT_KEYS and v is not None}
            opts.update({k: v for k, v in extra.items() if v is not None})
            return value, opts
    raise ValueError("add_memory needs the memory text in `text` (aliases: `content`, `memory`)")


def _store():
    from memoria import store  # heavy import (torch, mem0) only when a tool or route runs

    return store


@mcp.tool()
def add_memory(
    text: str | None = None,
    content: str | None = None,
    memory: str | None = None,
    arguments: dict | None = None,
    agent: str | None = None,
    infer: bool | None = None,
    scope: str | None = None,
    force: bool | None = None,
) -> list[dict] | dict:
    """Store a durable fact about the user, their projects or their setup. Put the fact in `text`
    (`content` and `memory` are accepted aliases).

    Default infer=False: stored verbatim (no LLM call); a near-duplicate in the same scope is not
    added (the existing memory comes back; use update_memory, or force=true).
    infer=True: an LLM extracts and deduplicates facts and may update/merge existing memories.
    scope: the default person's own (default) or "shared". Never store secrets, tokens or passwords.
    """
    body, opts = resolve_add_args(text, content, memory, arguments, agent=agent, infer=infer, scope=scope,
                                  force=force)
    store = _store()
    if opts.get("infer"):
        return store.add(body, agent=opts.get("agent") or AGENT, infer=True)
    return store.add_literal(body, author=config.PEOPLE[0], scope=opts.get("scope"), agent=opts.get("agent") or AGENT,
                             force=bool(opts.get("force")))


@mcp.tool()
def update_memory(id: str | None = None, text: str | None = None, scope: str | None = None,
                  memory_id: str | None = None) -> dict:
    """Replace a memory's text (re-embedded) and/or change its scope (a person's name or "shared").
    Use it instead of adding a near-duplicate. A new text without a "[Name]" prefix keeps the old prefix."""
    mid = id or memory_id
    if not mid:
        raise ValueError("update_memory needs `id`")
    return _store().update(mid, text=text, scope=scope)


@mcp.tool()
def search_memories(query: str, limit: int = 8, agent: str | None = None, viewer: str | None = None) -> list[dict]:
    """Semantic search over the memories `viewer` can see: their own scope plus "shared" (default viewer:
    the first configured person). Optionally restrict to memories tagged with `agent`."""
    return _store().search(query, agent=agent, limit=limit, viewer=viewer or config.PEOPLE[0])


@mcp.tool()
def list_memories(limit: int = 100, agent: str | None = None) -> list[dict]:
    """List stored memories (optionally only those tagged with `agent`)."""
    return _store().list_all(agent=agent, limit=limit)


@mcp.tool()
def delete_memory(memory_id: str) -> str:
    """Delete one memory by id."""
    _store().delete(memory_id)
    return f"deleted {memory_id}"


# --- JSON API (HTTP mode only) -----------------------------------------------------------------

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _api_route(path: str, methods: list[str]):
    """Register a /v1 route whose sync handler takes the JSON body (dict) and returns a dict.

    No auth: the server binds 127.0.0.1 only. Browsers are kept out by requiring a loopback Host
    (DNS rebinding) and `Content-Type: application/json` on POST (forces a CORS preflight, never answered).
    """

    def decorator(fn: Callable[[dict], dict]):
        async def endpoint(request):
            import anyio
            from starlette.responses import JSONResponse

            host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
            client = request.client.host if request.client else ""
            if host not in _LOOPBACK or client not in _LOOPBACK:
                return JSONResponse({"error": "loopback only"}, status_code=403)
            body: Any = {}
            if request.method == "POST":
                if "application/json" not in (request.headers.get("content-type") or ""):
                    return JSONResponse({"error": "Content-Type must be application/json"}, status_code=415)
                try:
                    body = await request.json()
                except ValueError:
                    return JSONResponse({"error": "invalid JSON"}, status_code=400)
                if not isinstance(body, dict):
                    return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
            try:
                result = await anyio.to_thread.run_sync(fn, body)
            except PermissionError as e:
                return JSONResponse({"error": str(e)}, status_code=403)
            except LookupError as e:
                return JSONResponse({"error": str(e)}, status_code=404)
            except (ValueError, TypeError) as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            return JSONResponse(result)

        mcp.custom_route(path, methods=methods, include_in_schema=False)(endpoint)
        return fn

    return decorator


def _req(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{key}` is required")
    return value


_RECALL_KEYS = ("z", "z_rare", "max_df", "prefix_len", "k", "budget_chars", "min_chars", "max_query_chars")


@_api_route("/v1/health", ["GET"])
def api_health(_body: dict) -> dict:
    store = _store()
    return {"ok": True, "memories": len(store.index()), "model": config.EMBED_MODEL}


@_api_route("/v1/recall", ["POST"])
def api_recall(body: dict) -> dict:
    overrides = {k: body[k] for k in _RECALL_KEYS if body.get(k) is not None}
    return _store().recall(_req(body, "text"), viewer=_req(body, "viewer"), overrides=overrides)


@_api_route("/v1/search", ["POST"])
def api_search(body: dict) -> dict:
    limit = int(body.get("limit") or 8)
    items = _store().search(_req(body, "query"), viewer=_req(body, "viewer"), limit=max(1, min(limit, 50)))
    return {"items": items}


@_api_route("/v1/add", ["POST"])
def api_add(body: dict) -> dict:
    text, _ = resolve_add_args(body.get("text"), body.get("content"), body.get("memory"))
    return _store().add_literal(text, author=_req(body, "author"), scope=body.get("scope"),
                                agent=body.get("agent"), force=bool(body.get("force")))


@_api_route("/v1/update", ["POST"])
def api_update(body: dict) -> dict:
    return _store().update(_req(body, "id"), text=body.get("text"), scope=body.get("scope"),
                           viewer=body.get("viewer"))


@_api_route("/v1/list", ["POST"])
def api_list(body: dict) -> dict:
    """Admin listing (no viewer: loopback callers already see every scope)."""
    limit = int(body.get("limit") or 100)
    return {"items": _store().list_all(agent=body.get("agent"), limit=max(1, min(limit, 5000)))}


@_api_route("/v1/forget", ["POST"])
def api_forget(body: dict) -> dict:
    mid = _req(body, "id")
    _store().delete(mid, viewer=body.get("viewer"))
    return {"id": mid, "deleted": True}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(prog="memoria-mcp")
    p.add_argument("--http", action="store_true", help="serve streamable HTTP + /v1 JSON API on 127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.http:
        import threading

        # Load the model and the recall index now: the first request must not pay ~6 s.
        threading.Thread(target=lambda: _store().warmup(), name="memoria-warmup", daemon=True).start()
        mcp.run("streamable-http", host="127.0.0.1", port=args.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
