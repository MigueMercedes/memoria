"""memoria CLI: setup / add / search / list / delete.

Examples:
  memoria setup
  memoria add "Prefers uv over pip for Python projects" --agent claude-code
  memoria add --raw "The Bluefin API listens on port 4100"
  memoria search "which port does Bluefin use"
  memoria list --agent codex
  memoria delete <memory-id>

`add` without --raw calls the LLM (Claude Haiku) to extract facts, so it needs
your own ANTHROPIC_API_KEY, in the environment or in the secrets file (MEMORIA_SECRETS_FILE,
default ~/.config/memoria/secrets.env).
"""

from __future__ import annotations

import argparse
import json
import sys


def _print(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="memoria", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", default=None, help="mem0 user_id (default: $MEMORIA_USER or 'default')")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="create the data dir and download both models (run once before the service)")

    a = sub.add_parser("add", help="store a memory")
    a.add_argument("text")
    a.add_argument("--agent", help="tag: which agent stored it (claude-code, codex, ...)")
    a.add_argument("--raw", action="store_true", help="store verbatim, no LLM extraction (free)")

    s = sub.add_parser("search", help="semantic search")
    s.add_argument("query")
    s.add_argument("--agent")
    s.add_argument("-n", "--limit", type=int, default=8)

    ls = sub.add_parser("list", help="list memories")
    ls.add_argument("--agent")
    ls.add_argument("-n", "--limit", type=int, default=100)

    d = sub.add_parser("delete", help="delete a memory by id")
    d.add_argument("ids", nargs="+")

    args = p.parse_args(argv)

    from memoria import config, store  # heavy import (torch, model) only after arg parsing

    user = args.user or config.DEFAULT_USER
    if args.cmd == "setup":
        _print(store.setup())
    elif args.cmd == "add":
        _print(store.add(args.text, agent=args.agent, user_id=user, infer=not args.raw))
    elif args.cmd == "search":
        _print(store.search(args.query, agent=args.agent, user_id=user, limit=args.limit))
    elif args.cmd == "list":
        _print(store.list_all(agent=args.agent, user_id=user, limit=args.limit))
    elif args.cmd == "delete":
        for mid in args.ids:
            store.delete(mid)
        _print({"deleted": args.ids})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
