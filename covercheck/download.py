"""Step 1 of the pipeline: download the NCD Manual PDFs from CMS.

Run it with:  python -m covercheck.download
"""

from __future__ import annotations

import sys
import time

import requests

from . import config

HEADERS = {
    # Some government sites reject requests that do not look like a browser.
    "User-Agent": "Mozilla/5.0 (CoverCheck student portfolio project; educational use)"
}


def _looks_like_pdf(content: bytes) -> bool:
    return content[:5] == b"%PDF-"


def download_part(part: str, force: bool = False) -> bool:
    """Download one part. Returns True if the PDF is on disk afterwards."""
    info = config.NCD_PARTS[part]
    target = config.RAW_DIR / f"ncd_{part}.pdf"
    if target.exists() and not force:
        print(f"  [skip] {target.name} already downloaded")
        return True

    for url in info["urls"]:
        try:
            print(f"  [get ] {info['label']} from {url}")
            resp = requests.get(url, headers=HEADERS, timeout=60)
            if resp.status_code == 200 and _looks_like_pdf(resp.content):
                target.write_bytes(resp.content)
                print(f"  [ok  ] saved {target.name} ({len(resp.content) / 1e6:.1f} MB)")
                return True
            print(f"  [warn] HTTP {resp.status_code}, or the file was not a PDF; trying next URL")
        except requests.RequestException as exc:
            print(f"  [warn] {exc}; trying next URL")
        time.sleep(1)

    print(
        f"  [FAIL] could not download {part}. Open one of these links in your browser,\n"
        f"         save the PDF as data/raw/ncd_{part}.pdf, and run this again:\n         "
        + "\n         ".join(info["urls"])
    )
    return False


def main(force: bool = False) -> int:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading the Medicare NCD Manual (4 PDFs)...")
    ok = [download_part(p, force=force) for p in config.NCD_PARTS]
    print(f"Done: {sum(ok)}/{len(ok)} parts on disk in {config.RAW_DIR}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))
