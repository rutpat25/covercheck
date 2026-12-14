"""STRETCH STEP (version 2): explore the CMS Coverage API for LOCAL policies.

This only uses endpoints that do NOT need the AMA/ADA/AHA license token:
the list of states and the "Final LCDs" report (titles, IDs, contractors).
It saves the raw JSON so you can see the exact field names before we write
code that depends on them.

    python scripts/explore_lcd_api.py

Then open data/raw/api_*.json, or paste this script's output to Claude, and
we will wire "local rules for your state" into the app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from covercheck import config  # noqa: E402

BASE = "https://api.coverage.cms.gov"
ENDPOINTS = {
    "states": "/v1/metadata/states",
    "final_lcds": "/v1/reports/local-coverage-final-lcds",
    "ncd_report": "/v1/reports/national-coverage-ncd",
}


def describe(obj, depth: int = 0) -> None:
    pad = "  " * depth
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:25]:
            kind = type(v).__name__
            preview = "" if isinstance(v, (dict, list)) else f" = {str(v)[:60]!r}"
            print(f"{pad}{k} ({kind}){preview}")
            if isinstance(v, (dict, list)) and depth < 2:
                describe(v, depth + 1)
    elif isinstance(obj, list):
        print(f"{pad}[list of {len(obj)}] first item:")
        if obj:
            describe(obj[0], depth + 1)


def main() -> int:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in ENDPOINTS.items():
        url = BASE + path
        print(f"\n===== {name}: GET {url}")
        try:
            r = requests.get(url, timeout=60, headers={"Accept": "application/json"})
        except requests.RequestException as exc:
            print(f"  request failed: {exc}")
            continue
        print(f"  HTTP {r.status_code}, {len(r.content)} bytes")
        try:
            data = r.json()
        except ValueError:
            print("  not JSON:", r.text[:300])
            continue
        out = config.RAW_DIR / f"api_{name}.json"
        out.write_text(json.dumps(data, indent=2))
        print(f"  saved {out}")
        describe(data, 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
