#!/usr/bin/env python3
"""Render the path-independent Qwen4 P100 engine config for your machine.

Usage:
  python3 render_config.py \
      --strata-dir /path/to/Strata \
      --data-dir  /path/to/data/qwen4-35b-q4kxl \
      --api-key   "$STRATA_API_KEY" \
      --out       /path/to/data/qwen4-35b-q4kxl/qwen4-35b-q4kxl.docker.json

Defaults: template next to this script, absolute paths required.
The template uses {{STRATA_DIR}}, {{DATA_DIR}} and {{API_KEY}} placeholders.
"""
import argparse
import json
import os
import sys


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", default=os.path.join(here, "qwen4-35b-q4kxl.docker.json.template"))
    ap.add_argument("--strata-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    strata_dir = os.path.abspath(a.strata_dir).rstrip("/")
    data_dir = os.path.abspath(a.data_dir).rstrip("/")
    for name, val in (("--strata-dir", strata_dir), ("--data-dir", data_dir)):
        if not os.path.isdir(val):
            print(f"error: {name} is not a directory: {val}", file=sys.stderr)
            return 2
    if not a.api_key or a.api_key in ("{{API_KEY}}", "REPLACE_WITH_YOUR_API_KEY"):
        print("error: --api-key must be a real key (generate one with secrets.token_urlsafe)", file=sys.stderr)
        return 2

    with open(a.template, encoding="utf-8") as f:
        text = f.read()
    for old, new in (("{{STRATA_DIR}}", strata_dir), ("{{DATA_DIR}}", data_dir), ("{{API_KEY}}", a.api_key)):
        text = text.replace(old, new)
    if "{{" in text:
        print("error: unresolved placeholders remain in template", file=sys.stderr)
        return 2
    cfg = json.loads(text)  # validate

    # sanity: the files that must exist before launch
    checks = [
        cfg["exe"],
        cfg["args"][cfg["args"].index("--pack") + 1],
        cfg["args"][cfg["args"].index("--native") + 1],
        cfg["args"][cfg["args"].index("--expert-profile") + 1],
        cfg["vision"]["exe"],
    ]
    # The drafter path is optional here: the default Qwen4 config uses the MTP sidecar
    # (--mtp DIR); older configs may name a DFlash2 pack (--draft-model FILE).
    for flag in ("--draft-model", "--mtp"):
        if flag in cfg["args"]:
            checks.append(cfg["args"][cfg["args"].index(flag) + 1])
    missing = [p for p in checks if not os.path.exists(p)]
    if missing:
        print("warning: these required paths do not exist yet:", file=sys.stderr)
        for p in missing:
            print("  " + p, file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    try:
        os.chmod(a.out, 0o600)
    except OSError:
        pass
    print(f"wrote {a.out}")
    if missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
