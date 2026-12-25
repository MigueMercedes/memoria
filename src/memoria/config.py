"""Paths, defaults, the people who share the store, and the mem0 config dict.

`prepare_env()` MUST run before anything imports `mem0` (store.py does it), because mem0 reads
MEM0_DIR and MEM0_TELEMETRY at import time.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# --- Locations ---------------------------------------------------------------
DATA_DIR = Path(os.environ.get("MEMORIA_DATA_DIR", Path.home() / ".local/share/memoria"))
QDRANT_DIR = DATA_DIR / "qdrant"
HISTORY_DB = DATA_DIR / "history.db"
MEM0_DIR = DATA_DIR / "mem0"  # mem0's own scratch dir (replaces ~/.mem0)

# --- Model choices -------------------------------------------------------------
EMBED_MODEL = os.environ.get("MEMORIA_EMBED_MODEL", "google/embeddinggemma-2")
EMBED_DIMS = int(os.environ.get("MEMORIA_EMBED_DIMS", "768"))  # 768 native; MRL allows 512/256/128
BM25_MODEL = "Qdrant/bm25"  # keyword half of the hybrid search; mem0 hardcodes this name
LLM_MODEL = os.environ.get("MEMORIA_LLM_MODEL", "claude-haiku-5-5")
LLM_EFFORT = os.environ.get("MEMORIA_LLM_EFFORT", "low")

# Secrets live outside the repo and outside agent configs. Only ANTHROPIC_* keys are read from it.
SECRETS_FILE = Path(os.environ.get("MEMORIA_SECRETS_FILE", Path.home() / ".config/memoria/secrets.env"))

COLLECTION = "memoria"
DEFAULT_USER = os.environ.get("MEMORIA_USER", "default")  # mem0 user_id: one namespace for the whole store

# --- People and scopes -----------------------------------------------------------
SHARED = "shared"  # the scope everybody sees
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def parse_people(raw: str) -> tuple[str, ...]:
    """"Alex, robin" -> ("alex", "robin"). Each name is a person and also their private scope."""
    names = tuple(n.strip().lower() for n in raw.split(",") if n.strip())
    if not names:
        raise ValueError("MEMORIA_PEOPLE needs at least one name")
    for n in names:
        if n == SHARED or not _NAME_RE.fullmatch(n):
            raise ValueError(f"MEMORIA_PEOPLE: invalid name {n!r} (letters, digits, - and _; {SHARED!r} is reserved)")
    if len(set(names)) != len(names):
        raise ValueError("MEMORIA_PEOPLE: repeated name")
    return names


# The first one is the owner: memories without a scope are theirs, and so are MCP writes.
PEOPLE = parse_people(os.environ.get("MEMORIA_PEOPLE", "owner"))

# Literal adds: a memory in the same scope at or above this cosine counts as a duplicate.
DEDUPE_COSINE = float(os.environ.get("MEMORIA_DEDUPE_COSINE", "0.92"))


def prepare_env() -> None:
    """Create private data dirs and set env vars mem0 reads at import time."""
    for d in (DATA_DIR, QDRANT_DIR, MEM0_DIR):
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o700)
    os.environ.setdefault("MEM0_DIR", str(MEM0_DIR))
    load_secrets()
    # mem0 OSS ships PostHog telemetry enabled by default; keep everything local.
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # BM25 sparse model for Qdrant hybrid search; fastembed defaults to /tmp (lost on reboot).
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache/fastembed"))


def load_secrets() -> None:
    """Load ANTHROPIC_* vars from SECRETS_FILE if present (never overrides the environment)."""
    try:
        lines = SECRETS_FILE.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.removeprefix("export ").partition("=")
        key, val = key.strip(), val.strip().strip("'\"")
        if key.startswith("ANTHROPIC_") and val:
            os.environ.setdefault(key, val)


def mem0_config() -> dict:
    return {
        "embedder": {
            # Provider "huggingface" is remapped to memoria.embedder.GemmaEmbedding (see store.py).
            "provider": "huggingface",
            "config": {
                "model": EMBED_MODEL,
                "embedding_dims": EMBED_DIMS,
                # Passed verbatim to SentenceTransformer(...).
                "model_kwargs": {
                    "device": "cpu",
                    "truncate_dim": EMBED_DIMS if EMBED_DIMS != 768 else None,
                    # Text-only: skip the vision (170M) and audio (300M) encoders.
                    "config_kwargs": {"vision_config": None, "audio_config": None},
                    # float32 on CPU; never float16 (model overflows).
                    "model_kwargs": {"dtype": "float32"},
                },
            },
        },
        "llm": {
            # Provider "anthropic" is remapped to memoria.llm.HaikuLLM (see store.py).
            "provider": "anthropic",
            "config": {
                "model": LLM_MODEL,
                "max_tokens": 8000,
                # Current Claude models reject temperature/top_p/top_k; mem0 would send them for Haiku.
                "enable_sampling_parameters": False,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": COLLECTION,
                "embedding_model_dims": EMBED_DIMS,
                "path": str(QDRANT_DIR),  # embedded/local mode: no server, no Docker
                "on_disk": True,
            },
        },
        "history_db_path": str(HISTORY_DB),
    }
