"""Thin facade over mem0.Memory shared by the CLI, the MCP server and the HTTP API."""

from __future__ import annotations

import atexit
import logging
import re
import threading
from functools import lru_cache
from typing import Any

from memoria import config

config.prepare_env()  # must run before mem0 is imported

from mem0 import Memory  # noqa: E402
from mem0.utils.factory import EmbedderFactory, LlmFactory  # noqa: E402

from memoria import recall as R  # noqa: E402

# Swap in our subclasses under the provider names mem0's config validators accept.
EmbedderFactory.provider_to_class["huggingface"] = "memoria.embedder.GemmaEmbedding"
LlmFactory.provider_to_class["anthropic"] = (
    "memoria.llm.HaikuLLM",
    LlmFactory.provider_to_class["anthropic"][1],
)

logging.getLogger("mem0").setLevel(logging.ERROR)
log = logging.getLogger("memoria")

# Qdrant local mode and the embedder are not meant for concurrent writers; the HTTP API runs handlers
# on worker threads, so every store operation is serialized (each one takes ~50 ms).
_lock = threading.RLock()


class NotFound(LookupError):
    """No visible memory with that id."""


@lru_cache(maxsize=1)
def memory() -> Memory:
    m = Memory.from_config(config.mem0_config())
    if config.HISTORY_DB.exists():
        config.HISTORY_DB.chmod(0o600)
    atexit.register(m.vector_store.client.close)  # release the Qdrant folder lock cleanly
    return m


def _filters(user_id: str, agent: str | None) -> dict[str, Any]:
    f: dict[str, Any] = {"user_id": user_id}
    if agent:
        f["agent"] = agent
    return f


def _slim(item: dict) -> dict:
    meta = item.get("metadata") or {}
    out = {"id": item["id"], "memory": item.get("memory"), "agent": meta.get("agent"), "scope": R.scope_of(meta)}
    if meta.get("author"):
        out["author"] = meta["author"]
    if item.get("score") is not None:
        out["score"] = round(float(item["score"]), 4)
    for k in ("created_at", "updated_at"):
        if item.get(k):
            out[k] = item[k]
    return out


# --- Recall index (every vector in RAM, refreshed on each write) ------------------------

_index = R.RecallIndex()
_index_loaded = False


def _dense(vector: Any) -> list[float] | None:
    """mem0 stores the dense vector under the unnamed slot "" next to the BM25 sparse one."""
    if isinstance(vector, dict):
        vector = vector.get("")
    return list(vector) if vector is not None else None


def _row(point: Any, user_id: str) -> tuple[str, str, str, list[float]] | None:
    payload = point.payload or {}
    vec = _dense(point.vector)
    if payload.get("user_id") != user_id or vec is None:
        return None
    return str(point.id), payload.get("data") or "", R.scope_of(payload), vec


def index(user_id: str = config.DEFAULT_USER) -> R.RecallIndex:
    global _index_loaded
    with _lock:
        if not _index_loaded:
            vs = memory().vector_store
            rows, offset = [], None
            while True:
                points, offset = vs.client.scroll(
                    collection_name=vs.collection_name, limit=256, offset=offset,
                    with_payload=True, with_vectors=True,
                )
                rows += [r for p in points if (r := _row(p, user_id))]
                if offset is None:
                    break
            _index.replace_all(rows)
            _index_loaded = True
        return _index


def _refresh(ids: list[str], user_id: str = config.DEFAULT_USER) -> None:
    """Re-read these points (with vectors) into the index; ids that no longer exist are dropped."""
    if not _index_loaded or not ids:
        return
    vs = memory().vector_store
    found = {str(p.id): p for p in vs.client.retrieve(vs.collection_name, ids=list(ids), with_payload=True,
                                                     with_vectors=True)}
    for mid in ids:
        row = _row(found[mid], user_id) if mid in found else None
        if row:
            _index.upsert(*row)
        else:
            _index.remove(mid)


def warmup() -> None:
    """Load the model and the index (the first recall must not pay ~6 s)."""
    try:
        with _lock:
            memory()
            index()
    except Exception:  # pragma: no cover - surfaced again by the first real call
        log.exception("memoria warmup failed")


def setup() -> dict[str, str]:
    """Create the data dir and download both models, so the service can then run offline.

    mem0 loads the BM25 model on the first write and only logs a warning when it cannot, which would
    leave memories without keyword search. Loading it here makes that failure visible.
    """
    from fastembed import SparseTextEmbedding

    with _lock:
        memory()
        SparseTextEmbedding(model_name=config.BM25_MODEL)
    return {"data_dir": str(config.DATA_DIR), "embedding_model": config.EMBED_MODEL, "bm25_model": config.BM25_MODEL}


# --- Scope rules ------------------------------------------------------------------------


def _check_viewer(viewer: str | None) -> str | None:
    if viewer is not None and viewer not in R.viewers():
        raise ValueError(f"viewer must be one of {', '.join(R.viewers())}")
    return viewer


def _check_scope(scope: str, writer: str | None) -> str:
    if scope not in R.scopes():
        raise ValueError(f"scope must be one of {', '.join(R.scopes())}")
    if writer is not None and scope not in R.visible_scopes(writer):
        raise PermissionError(f"{writer} cannot write scope {scope!r}")
    return scope


def _visible_point(memory_id: str, viewer: str | None):
    """The stored point, or NotFound when missing or outside the viewer's scopes."""
    try:
        point = memory().vector_store.get(vector_id=memory_id)
    except ValueError:  # not a valid point id (Qdrant wants a UUID or an int)
        point = None
    if point is None or (point.payload or {}).get("user_id") != config.DEFAULT_USER:
        raise NotFound(f"memory {memory_id} not found")
    if viewer is not None and R.scope_of(point.payload) not in R.visible_scopes(viewer):
        raise NotFound(f"memory {memory_id} not found")
    return point


_PREFIX_RE = re.compile(r"^\s*\[[^\]\n]{1,40}\]\s*")


# --- Operations -------------------------------------------------------------------------


def add(text: str, *, agent: str | None = None, user_id: str = config.DEFAULT_USER, infer: bool = True) -> list[dict]:
    """Store a memory. infer=True lets the LLM extract/merge facts (costs an API call)."""
    metadata = {"agent": agent} if agent else None
    with _lock:
        res = memory().add(
            [{"role": "user", "content": text}], user_id=user_id, metadata=metadata, infer=infer
        )
        results = res.get("results", []) if isinstance(res, dict) else res
        _refresh([str(r["id"]) for r in results if isinstance(r, dict) and r.get("id")], user_id)
    return results


def add_literal(text: str, *, author: str | None = None, scope: str | None = None, agent: str | None = None,
                force: bool = False, dedupe_threshold: float | None = None) -> dict:
    """Store ``text`` verbatim (no LLM) with scope/author metadata (author defaults to the owner).

    Unless ``force``, a memory in the same scope with cosine >= the dedupe threshold blocks the add:
    ``{"duplicate": true, "existing": {id, text, score}}`` comes back instead.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("text is empty")
    author = author or R.owner()
    if author not in R.viewers():
        raise ValueError(f"author must be one of {', '.join(R.viewers())}")
    scope = _check_scope(scope or author, author)
    threshold = config.DEDUPE_COSINE if dedupe_threshold is None else float(dedupe_threshold)
    with _lock:
        m = memory()
        vec = m.embedding_model.embed(text, "add")
        if not force:
            near = index().nearest(vec, frozenset({scope}), threshold=threshold)
            if near:
                entry, score = near
                return {"duplicate": True, "existing": {"id": entry.id, "text": entry.text, "score": round(score, 4)}}
        metadata = {"scope": scope, "author": author}
        if agent:
            metadata["agent"] = agent
        res = m.add([{"role": "user", "content": text}], user_id=config.DEFAULT_USER, metadata=metadata, infer=False)
        results = res.get("results", []) if isinstance(res, dict) else res
        mid = str(results[0]["id"])
        index()
        _index.upsert(mid, text, scope, vec)
    return {"duplicate": False, "id": mid, "text": text, "scope": scope, "author": author}


def update(memory_id: str, *, text: str | None = None, scope: str | None = None, viewer: str | None = None,
           keep_prefix: bool = True) -> dict:
    """Replace a memory's text (re-embedded) and/or move it to another scope; other metadata stays.

    With ``keep_prefix`` a new text without a leading "[Name]" keeps the old one's prefix.
    ``viewer`` (optional) restricts the change to memories that person can see and scopes they may write.
    """
    _check_viewer(viewer)
    text = text.strip() if isinstance(text, str) else None
    if not text and scope is None:
        raise ValueError("nothing to update: give text and/or scope")
    if scope is not None:
        _check_scope(scope, viewer)
    with _lock:
        point = _visible_point(memory_id, viewer)
        old = (point.payload or {}).get("data") or ""
        if text and keep_prefix and not _PREFIX_RE.match(text) and (m := _PREFIX_RE.match(old)):
            text = m.group(0).strip() + " " + text
        memory().update(memory_id, text=text or None, metadata={"scope": scope} if scope else None)
        index()
        _refresh([memory_id])
        entry = _index.get(memory_id)
    return {"id": memory_id, "text": entry.text if entry else text or old,
            "scope": entry.scope if entry else scope or R.scope_of(point.payload)}


def search(query: str, *, agent: str | None = None, user_id: str = config.DEFAULT_USER, limit: int = 8,
           viewer: str | None = None) -> list[dict]:
    """Hybrid mem0 search; with ``viewer`` only that person's visible scopes come back."""
    _check_viewer(viewer)
    top_k = max(limit * 5, 50) if viewer else limit
    with _lock:
        res = memory().search(query, top_k=top_k, filters=_filters(user_id, agent))
    items = [_slim(r) for r in res.get("results", [])]
    if viewer:
        scopes = R.visible_scopes(viewer)
        items = [i for i in items if i["scope"] in scopes]
    return items[:limit]


def recall(text: str, *, viewer: str, overrides: dict[str, Any] | None = None) -> dict:
    """Memories worth auto-injecting for this message (see recall.py), or a skipped_reason."""
    scopes = R.visible_scopes(viewer)
    cfg = R.RecallConfig().with_overrides(overrides)
    reason = R.trivial_reason(text, cfg.min_chars)
    if reason:
        return {"items": [], "skipped_reason": reason}
    with _lock:
        idx = index()
        if not len(idx):
            return {"items": [], "skipped_reason": "empty"}
        query = text[: cfg.max_query_chars]
        vec = memory().embedding_model.embed(query, "search")
        hits = idx.recall(vec, query, scopes, cfg)
    return {"items": [h.as_dict() for h in hits]}


def list_all(*, agent: str | None = None, user_id: str = config.DEFAULT_USER, limit: int = 100) -> list[dict]:
    with _lock:
        res = memory().get_all(filters=_filters(user_id, agent), top_k=limit)
    return [_slim(r) for r in res.get("results", [])]


def delete(memory_id: str, *, viewer: str | None = None) -> None:
    _check_viewer(viewer)
    with _lock:
        _visible_point(memory_id, viewer)
        memory().delete(memory_id)
        _index.remove(memory_id)
