"""Auto-recall gate: which stored memories are worth injecting into an agent turn.

mem0's search score is useless as an injection gate (0.8-0.9 for almost anything, even "ok
thanks"). What works, measured on a personal store of ~400 memories (16/18 hits, 0 false injections on
negative and trivial messages):

1. Cosine between the query embedding and EVERY memory vector, turned into a z-score over the whole
   store (z = (cos - mean) / std), so a viewer with few visible memories still gets a stable baseline.
   Only memories in the viewer's scopes are candidates. One that stands out (z >= 3.0) is injected.
2. A memory that shares a RARE term with the message (document frequency <= 12 across the store)
   is injected from z >= 2.5. A message token absent from the corpus may match a memory
   token by its 5-char prefix (both >= 5 chars), to catch inflections ("migracion"/"migraciones").
3. Sorted by cosine, capped at k memories and a char budget (the first one always fits).

Everything here is pure (numpy and the configured names only): no model, no store. ``store.py`` feeds it vectors.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import Any, Iterable

import numpy as np

from memoria import config

# --- Scopes ------------------------------------------------------------------------


def viewers() -> tuple[str, ...]:
    return config.PEOPLE


def scopes() -> tuple[str, ...]:
    """Every scope that can be written: one per person, plus the shared one."""
    return (*config.PEOPLE, config.SHARED)


def owner() -> str:
    return config.PEOPLE[0]


def visible_scopes(viewer: str) -> frozenset[str]:
    if viewer not in viewers():
        raise ValueError(f"unknown viewer {viewer!r} (expected one of {', '.join(viewers())})")
    return frozenset({viewer, config.SHARED})


def scope_of(meta: dict[str, Any] | None) -> str:
    """The stored scope; a memory without one belongs to the owner. A scope that is no longer configured
    is returned as is, so nobody sees it: removing a person must not hand their memories to someone else."""
    return (meta or {}).get("scope") or owner()


# --- Config ------------------------------------------------------------------------


@dataclass(frozen=True)
class RecallConfig:
    z: float = 3.0  # "standout" threshold
    z_rare: float = 2.5  # threshold when a rare term is shared
    max_df: int = 12  # a term is rare when at most this many visible memories contain it
    prefix_len: int = 5  # inflection match for tokens absent from the corpus
    k: int = 5
    budget_chars: int = 1200
    min_chars: int = 12  # shorter messages are trivial
    max_query_chars: int = 1500

    def with_overrides(self, overrides: dict[str, Any] | None) -> "RecallConfig":
        """Copy with the known, non-null keys of ``overrides`` (unknown keys are ignored)."""
        if not overrides:
            return self
        changes: dict[str, Any] = {}
        for f in fields(self):
            v = overrides.get(f.name)
            if v is None:
                continue
            try:
                changes[f.name] = int(v) if f.type in ("int", int) else float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{f.name} must be a number, got {v!r}") from None
        return replace(self, **changes)


# --- Text ------------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*[a-z0-9]|[a-z0-9]")

STOPWORDS = frozenset(
    """
    a al algo algun alguna algunas alguno algunos ante antes aqui asi aun aunque bien cada como con contra
    cual cuales cuando cuanto de del desde donde dos el ella ellas ello ellos en entre era eran es esa esas
    ese eso esos esta estaba estan estar estas este esto estos estoy fue fueron ha habia han hasta hay he
    hoy la las le les lo los mas me mi mis mucho muy nada ni no nos nosotros o otra otras otro otros para
    pero poco por porque pues que quien se sea ser si sin sobre solo son su sus tambien tan tanto te tengo
    ti tiene tienen todo todos tu tus un una unas uno unos usted ustedes vez ya yo eh oye hola gracias ok
    dale listo vale bueno pues entonces ahora luego hace hacer haz puedes puede quiero quieres dime
    tenemos tener voy vas va vamos ver mira sabes creo
    about above after again all also am an and any are as at be been before being below between both but
    by can could did do does doing done for from had has have having he her here hers him his how i if in
    into is it its just me more most my no nor not now of off on once only or other our out over own same
    she should so some such than that the their them then there these they this those through to too
    under until up very was we were what when where which while who whom why will with would you your
    yours please thanks thank yes ok okay hi hey hello
    """.split()
)

# A message made only of these words (after folding, at most 6 of them) is an acknowledgement or a
# nudge ("ok, muchas gracias", "dale procede", "¿cómo vas?", "terminaste?"), not a question.
TRIVIAL_WORDS = frozenset(
    """
    ok okay oki okey dale si no gracias muchas mil listo lista procede retoma sigue seguimos continua
    como vas va terminaste ya vale perfecto genial bien bueno buenisimo claro de una hazlo porfa por favor
    excelente super oye y entonces eso exacto correcto avanza adelante
    yes no thanks thank you go ahead do it proceed done next lgtm k cool nice great sure yep nope
    """.split()
)


def fold(text: str) -> str:
    """Lowercase and strip accents ("Migración" -> "migracion")."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokenize(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(fold(text)) if len(t) >= 2 and t not in STOPWORDS}


def trivial_reason(text: str, min_chars: int = 12) -> str | None:
    """Why a message carries no recall signal, or None."""
    stripped = (text or "").strip()
    if len(stripped) < min_chars:
        return "too_short"
    words = re.findall(r"[a-z0-9]+", fold(stripped))
    if not words or (len(words) <= 6 and all(w in TRIVIAL_WORDS for w in words)):
        return "trivial"
    return None


# --- Index -------------------------------------------------------------------------------


@dataclass
class Entry:
    id: str
    text: str
    scope: str
    vector: np.ndarray  # unit length
    tokens: frozenset[str]


@dataclass
class Hit:
    id: str
    text: str
    score: float  # cosine
    z: float
    channel: str  # "standout" | "rare"

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "score": round(self.score, 4), "z": round(self.z, 3),
                "channel": self.channel}


def _unit(v: Iterable[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else a


class RecallIndex:
    """In-RAM copy of every memory vector, kept in sync by the store on each write."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, Entry] = {}
        self._views: dict[frozenset[str], tuple] = {}  # visible-scope set -> cached matrices/df

    # writes
    def replace_all(self, rows: Iterable[tuple[str, str, str, Iterable[float]]]) -> None:
        with self._lock:
            self._entries = {}
            for mid, text, scope, vec in rows:
                self._put(mid, text, scope, vec)
            self._views.clear()

    def upsert(self, mid: str, text: str, scope: str, vector: Iterable[float]) -> None:
        with self._lock:
            self._put(mid, text, scope, vector)
            self._views.clear()

    def remove(self, mid: str) -> None:
        with self._lock:
            if self._entries.pop(mid, None) is not None:
                self._views.clear()

    def _put(self, mid: str, text: str, scope: str, vec: Iterable[float]) -> None:
        self._entries[mid] = Entry(mid, text or "", scope or owner(), _unit(vec),
                                   frozenset(tokenize(text or "")))

    # reads
    def __len__(self) -> int:
        return len(self._entries)

    def get(self, mid: str) -> Entry | None:
        return self._entries.get(mid)

    def _view(self, scopes: frozenset[str]):
        with self._lock:
            cached = self._views.get(scopes)
            if cached is None:
                entries = [e for e in self._entries.values() if e.scope in scopes]
                matrix = (np.stack([e.vector for e in entries]) if entries
                          else np.zeros((0, 0), dtype=np.float32))
                df: Counter[str] = Counter()
                for e in entries:
                    df.update(e.tokens)
                cached = (entries, matrix, df)
                self._views[scopes] = cached
            return cached

    def nearest(self, query_vec: Iterable[float], scopes: frozenset[str], *, threshold: float) -> tuple[Entry, float] | None:
        """Most similar visible entry with cosine >= threshold (dedupe check)."""
        entries, matrix, _ = self._view(scopes)
        if not entries:
            return None
        cos = matrix @ _unit(query_vec)
        i = int(np.argmax(cos))
        return (entries[i], float(cos[i])) if cos[i] >= threshold else None

    def recall(self, query_vec: Iterable[float], query_text: str, scopes: frozenset[str],
               cfg: RecallConfig = RecallConfig()) -> list[Hit]:
        # The z-score baseline and the term rarity come from the WHOLE store, not only the viewer's
        # memories: a viewer with few visible memories would otherwise never reach z >= 3.
        # Only statistics cross scopes; hits are filtered to the viewer's scopes below.
        with self._lock:
            all_scopes = frozenset(e.scope for e in self._entries.values())
        entries, matrix, df = self._view(all_scopes)
        if len(entries) < 2:
            return []
        cos = matrix @ _unit(query_vec)
        std = float(cos.std())
        if std <= 1e-9:
            return []
        z = (cos - float(cos.mean())) / std

        rare = rare_terms(tokenize(query_text[: cfg.max_query_chars]), df, entries, cfg)
        hits: list[Hit] = []
        for i, e in enumerate(entries):
            if e.scope not in scopes:
                continue
            zi = float(z[i])
            if zi >= cfg.z:
                hits.append(Hit(e.id, e.text, float(cos[i]), zi, "standout"))
            elif zi >= cfg.z_rare and shares_rare(e.tokens, rare, cfg):
                hits.append(Hit(e.id, e.text, float(cos[i]), zi, "rare"))
        hits.sort(key=lambda h: h.score, reverse=True)
        return cap(hits, cfg)


def rare_terms(query_tokens: set[str], df: Counter, entries: list[Entry],
               cfg: RecallConfig) -> tuple[set[str], set[str]]:
    """(exact rare tokens, rare prefixes of tokens the corpus lacks).

    A prefix counts as rare like a term: at most ``max_df`` visible memories have a token starting with it.
    """
    exact = {t for t in query_tokens if 0 < df.get(t, 0) <= cfg.max_df}
    n = cfg.prefix_len
    wanted = {t[:n] for t in query_tokens if df.get(t, 0) == 0 and len(t) >= n}
    if not wanted:
        return exact, set()
    prefix_df: Counter[str] = Counter()
    for e in entries:
        prefix_df.update({t[:n] for t in e.tokens if len(t) >= n} & wanted)
    return exact, {p for p in wanted if 0 < prefix_df[p] <= cfg.max_df}


def shares_rare(tokens: frozenset[str], rare: tuple[set[str], set[str]], cfg: RecallConfig) -> bool:
    exact, prefixes = rare
    if exact & tokens:
        return True
    return bool(prefixes) and any(len(t) >= cfg.prefix_len and t[: cfg.prefix_len] in prefixes for t in tokens)


def cap(hits: list[Hit], cfg: RecallConfig) -> list[Hit]:
    out: list[Hit] = []
    used = 0
    for h in hits:
        if len(out) >= cfg.k:
            break
        if out and used + len(h.text) > cfg.budget_chars:
            continue
        out.append(h)
        used += len(h.text)
    return out
