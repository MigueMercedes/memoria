#!/usr/bin/env python3
"""Apply a reviewed cleanup plan to a running memoria service through its /v1 API.

Plan JSON: {"delete": [id, ...], "scope": {id: "<person>" | "shared", ...}}
Dry run by default; --apply makes the changes. Back up the data dir first (stop the service, copy, start).
Stdlib only, so it runs with any python3.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply a reviewed memoria cleanup plan (dry run by default).")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--apply", action="store_true", help="make the changes (default: dry run)")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    deletes = list(dict.fromkeys(plan.get("delete", [])))
    scopes = {k: v for k, v in plan.get("scope", {}).items() if k not in set(deletes)}
    print(f"{len(deletes)} deletes, {len(scopes)} scope changes")
    if not a.apply:
        print("dry run: nothing changed; re-run with --apply")
        return 0
    errors = 0
    for mid in deletes:
        try:
            post(a.url, "/v1/forget", {"id": mid})
        except urllib.error.HTTPError as e:
            errors += 1
            print(f"forget {mid[:8]}: HTTP {e.code} {e.read()[:200]!r}", file=sys.stderr)
    for mid, scope in scopes.items():
        try:
            post(a.url, "/v1/update", {"id": mid, "scope": scope})
        except urllib.error.HTTPError as e:
            errors += 1
            print(f"update {mid[:8]}: HTTP {e.code} {e.read()[:200]!r}", file=sys.stderr)
    print(f"done, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
