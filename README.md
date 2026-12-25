# memoria

Long-term memory for coding agents (Claude Code, Codex, or anything that speaks MCP or HTTP), stored on
your own machine. An agent saves a fact once; every agent can find it later by meaning, and a recall
endpoint picks only the few memories worth adding to a given message. One store can serve several
people, each with a private scope plus a shared one.

## Try it

Needs Linux, [uv](https://docs.astral.sh/uv/) and ~2 GB of free RAM.

```bash
uv sync
MEMORIA_SKIP_MODEL_TESTS=1 scripts/test.sh                       # tests: no API key, no model download

uv run memoria setup                                             # downloads the models (~1.5 GB), once
uv run memoria add --raw "The Bluefin API listens on port 4100"
uv run memoria search "which port does Bluefin use"
scripts/test.sh                                                  # all tests, now that the model is cached
```

## What you bring

- **Embedding model**: this repo ships no model weights. `memoria setup` (or the first run) downloads
  [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) from Hugging Face, and that
  model has its own terms: Google publishes it under the
  [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license), and its model card says that
  deployments must follow the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
  Read them before you use it; the MIT license of this repo does not cover the model. Keyword search also
  downloads the small [`Qdrant/bm25`](https://huggingface.co/Qdrant/bm25) files (Apache-2.0).
- **LLM (optional)**: only adds with fact extraction call an LLM (`infer=True` in the MCP tool, `memoria add`
  without `--raw` in the CLI). They send the text to the Anthropic API and need
  **your own Anthropic API key**, billed to you. Everything else works without a key and stays local.

## How it is built

A thin layer over [mem0](https://github.com/mem0ai/mem0) (Apache-2.0), installed as a dependency.

| Piece | Choice | Where it runs |
|---|---|---|
| Memory engine | `mem0ai` 2.2.1 (`Memory`) | in-process |
| Embeddings | `google/embeddinggemma-2` (text-only, 768d, float32 math; token table stored in bf16) via sentence-transformers | local CPU |
| Fact extraction LLM | Claude Haiku 5.5 (`claude-haiku-5-5`, effort `low`) | Anthropic API, only when `infer=True` |
| Vector store | Qdrant local/embedded mode (+ BM25 hybrid via fastembed) | `~/.local/share/memoria/qdrant` |
| History | SQLite | `~/.local/share/memoria/history.db` |

No separate database server, no Docker. mem0's telemetry (PostHog, on by default) is forced off.

## Layout

```
src/memoria/
  config.py      paths, model ids, mem0 config dict, env prep (import first)
  embedder.py    GemmaEmbedding: query/document prompts by mem0 memory_action
  compact.py     keep the token embedding table in bf16 (bit-identical vectors, ~290 MB less RSS)
  llm.py         HaikuLLM: mem0 AnthropicLLM + output_config.effort
  store.py       facade (add/add_literal/update/search/recall/list_all/delete) used by CLI, MCP and API
  recall.py      auto-recall gate (z-score + rare terms) over an in-RAM vector index; pure, numpy only
  cli.py         `memoria` command (setup, add, search, list, delete)
  mcp_server.py  `memoria-mcp` (stdio, or streamable HTTP on 127.0.0.1 + the /v1 JSON API)
tests/           unittest suite (scripts/test.sh)
```

Data: `~/.local/share/memoria/` (mode 700). Model cache: `~/.cache/huggingface` (~1.5 GB),
BM25 cache: `~/.cache/fastembed` (`Qdrant/bm25`, small). Override the data dir with `MEMORIA_DATA_DIR`.

## Why the two subclasses

- **Embedder**: mem0's `huggingface` embedder encodes without prompts. EmbeddingGemma is trained
  with task prefixes and retrieval is asymmetric, so `GemmaEmbedding` uses the `query` prompt for
  `memory_action="search"` and `document` otherwise. It also loads text-only
  (`config_kwargs={"vision_config": None, "audio_config": None}`, 271M params instead of 740M).
- **LLM**: mem0 sends `temperature` for Haiku models; current Claude models reject sampling params,
  so `enable_sampling_parameters=False`. Haiku 5.5 thinks adaptively at effort `medium` by default;
  `HaikuLLM` sends `output_config={"effort": "low"}` (fact extraction is simple) and `max_tokens=8000`.

Both are swapped in by overriding mem0's factory maps for the `huggingface` / `anthropic` provider
names, because mem0's config validators only accept built-in provider names.

## Configuration

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MEMORIA_PEOPLE` | `owner` | comma-separated names; each is a person and their private scope. The first is the owner |
| `MEMORIA_USER` | `default` | mem0 `user_id` of the whole store (one namespace, not a person) |
| `MEMORIA_DATA_DIR` | `~/.local/share/memoria` | store and history |
| `MEMORIA_SECRETS_FILE` | `~/.config/memoria/secrets.env` | `KEY=value` file; only `ANTHROPIC_*` keys are read, the environment wins |
| `MEMORIA_AGENT` | unset | tag for memories written through the MCP server |
| `MEMORIA_DEDUPE_COSINE` | `0.92` | similarity at which a literal add counts as a duplicate |
| `MEMORIA_LLM_MODEL`, `MEMORIA_LLM_EFFORT` | `claude-haiku-5-5`, `low` | fact extraction |
| `MEMORIA_EMBED_MODEL`, `MEMORIA_EMBED_DIMS` | `google/embeddinggemma-2`, `768` | embeddings |

Set `MEMORIA_PEOPLE` and `MEMORIA_USER` before you store anything: changing `MEMORIA_USER` later hides what
was saved under the old one.

## CLI

```bash
uv run memoria setup                                                 # create the data dir, download both models
uv run memoria add --raw "Prefers uv over pip" --agent claude-code   # verbatim, free
uv run memoria add "long text, the LLM extracts facts"                # 1 Haiku call (~8k input tokens)
uv run memoria search "python package manager" [--agent claude-code] [-n 5]
uv run memoria list [--agent codex]
uv run memoria delete <id> [<id>...]
```

All memories use one `user_id` (`MEMORIA_USER`); the writing agent is stored as `metadata.agent` (a tag, not a
mem0 `agent_id`, so every agent sees every memory; filter with `--agent`).

## Scopes and literal memories

With `MEMORIA_PEOPLE=alex,robin` the scopes are `alex`, `robin` and `shared`. Every literal memory carries
`metadata.scope` and `metadata.author`. A **viewer** sees their own scope plus `shared`, and an author can
only write to those two. Memories without a scope belong to the first person in the list. If you remove a
person from the list, their memories stay stored but no viewer sees them (the unfiltered listing still does).

Scopes keep memories from mixing; they are not access control. Any local process can call the API as any viewer.

Literal adds (`infer=False`, the default for the MCP tool and the only mode of the API) store the text
verbatim, no LLM and no translation, including a leading `[Alex]` / `[Robin]` prefix. If a
memory in the same scope has cosine >= 0.92 (`MEMORIA_DEDUPE_COSINE`) the add is refused with
`{"duplicate": true, "existing": {id, text, score}}`; pass `force` to add anyway, or update the
existing one. An update replaces the text (re-embedded) and/or the scope, keeps the other metadata,
and keeps the old `[Name]` prefix when the new text has none.

## Auto-recall (`recall.py`)

mem0's search score is no use as an injection gate (0.8-0.9 for nearly anything). Measured on a
personal store (412 memories: 16/18 hits, 0 false injections on negatives and trivial messages):

1. Embed the message with the query prompt; cosine against every memory vector (kept in RAM,
   refreshed on each write); z = (cos - mean) / std over the whole store (only the viewer's scopes
   are candidates, so a viewer with few memories still gets a stable baseline).
2. Inject z >= 3.0 ("standout"), plus z >= 2.5 when the memory shares a rare term with the message
   (folded tokens minus stopwords; rare = in <= 12 memories of the store; a message token absent from the
   corpus matches by 5-char prefix, for inflections; the prefix must be rare too).
3. Sort by cosine; at most 5 memories and 1200 chars (the first always fits). Messages under 12 chars
   or made only of acknowledgements ("ok thanks", "go ahead", "ok, muchas gracias") are
   skipped; the word lists cover English and Spanish.
   The query is cut to 1500 chars.

Every threshold is a request override: `z`, `z_rare`, `max_df`, `prefix_len`, `k`, `budget_chars`,
`min_chars`, `max_query_chars`.

Bulk cleanup: `scripts/apply-cleanup.py --plan plan.json` (dry run; `--apply` calls
`/v1/forget` and `/v1/update` on the running service). Plan: `{"delete": [ids], "scope": {id: scope}}`.

## HTTP JSON API

Served by `memoria-mcp --http` in the same process as the MCP endpoint (Qdrant allows one process per
data dir), on 127.0.0.1 only. No auth; requests must carry a loopback `Host` and POSTs need
`Content-Type: application/json` (keeps browsers out: DNS rebinding and no-preflight form posts).
Errors: 400 bad input, 403 scope not allowed, 404 unknown or invisible id.

| Route | Body | Returns |
|---|---|---|
| `GET /v1/health` | | `{ok, memories, model}` |
| `POST /v1/recall` | `{text, viewer, ...overrides}` | `{items: [{id, text, score, z, channel}], skipped_reason?}` |
| `POST /v1/search` | `{query, viewer, limit=8}` | `{items: [{id, memory, scope, author?, agent, score, ...}]}` |
| `POST /v1/add` | `{text, author, scope?, agent?, force?}` (`content`/`memory` accepted) | `{duplicate: false, id, text, scope, author}` or `{duplicate: true, existing}` |
| `POST /v1/update` | `{id, text?, scope?, viewer?}` | `{id, text, scope}` |
| `POST /v1/list` | `{agent?, limit=100}` | `{items: [...]}`, every scope (admin) |
| `POST /v1/forget` | `{id, viewer?}` | `{id, deleted: true}` |

`scope` on add defaults to the author's own scope. The service loads the model and the index at
startup (warmup thread), so the first recall does not pay ~6 s.

## MCP server

Tools: `add_memory(text, agent?, infer=False, scope?, force?)` (`content`, `memory` or a nested
`arguments` object are accepted too; agents send them often), `update_memory(id, text?, scope?)`,
`search_memories(query, limit=8, agent?, viewer?)`, `list_memories(limit=100, agent?)`,
`delete_memory(memory_id)`.

**Concurrency caveat**: Qdrant local mode locks the data dir to ONE process, and each process holds
the embedding model (~2 GB RSS). With stdio every client spawns its own server, so a second
concurrent client (or the CLI) fails with "Storage folder ... already accessed". Options:

1. stdio for a single client at a time (simplest).
2. One shared process: `memoria-mcp --http --port 8765` (`systemd/memoria-mcp.service` is a user unit for it) and point
   all agents at `http://127.0.0.1:8765/mcp`. The unit runs offline, so run `memoria setup` before you start it:
   without the BM25 model, memories are saved with no keyword search. The CLI cannot open the store while it runs.

Registration (with the repo at `~/memoria`):

```bash
# Claude Code (user scope, stdio)
claude mcp add memoria -s user -e MEMORIA_AGENT=claude-code -- ~/memoria/.venv/bin/memoria-mcp
# Codex
codex mcp add memoria --env MEMORIA_AGENT=codex -- ~/memoria/.venv/bin/memoria-mcp
# Shared HTTP variant
claude mcp add memoria -s user --transport http http://127.0.0.1:8765/mcp
codex mcp add memoria --url http://127.0.0.1:8765/mcp
```

## Measured (8-core desktop CPU, no GPU)

- Model load: ~6 s (first run downloads 1.5 GB). Process RSS: ~2.1 GB.
- Embedding: ~45 ms per query, ~460 ms per batch of 32.
- `add(infer=False)`: ~60-70 ms; `search`: ~45 ms.
- `infer=True` request: ~33k-char system prompt + messages -> roughly $0.001 per add on Haiku 5.5.

## Tests

`scripts/test.sh` runs everything on a throwaway data dir, without secrets and with Hugging Face offline.
`MEMORIA_SKIP_MODEL_TESTS=1` skips the two tests that load the model; the GitHub Actions workflow
(`.github/workflows/tests.yml`) runs that variant.

The integration test starts `memoria-mcp --http` on a free port with a throwaway data dir and
round-trips add/dedupe/recall/search/update/forget.

## Maintenance

- Upgrade: bump pins in `pyproject.toml`, `uv lock`, re-run a smoke test. Torch/torchvision come
  from the PyTorch CPU index (torchvision is needed only because the EmbeddingGemma 2 processor
  imports its video processor).
- Changing the embedding model or dimension requires a new, empty collection (vectors are not
  comparable across models).
- Backup = copy `~/.local/share/memoria/` while no memoria process is running.

## License

[MIT](LICENSE). Dependencies and the embedding model keep their own licenses.
