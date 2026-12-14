"""Print the Gemini models your API key can use, so you can pick an exact name.

    python scripts/list_models.py
Copy a name that contains "flash" into GEMINI_MODEL in your .env file.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from covercheck import config  # noqa: E402


def main() -> int:
    if not config.GEMINI_API_KEY:
        print("Set GEMINI_API_KEY in your .env file first.")
        return 1
    from google import genai

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            names.append(m.name.replace("models/", ""))
    for n in sorted(names):
        star = "  <- a good pick" if "flash" in n and "lite" not in n and "image" not in n else ""
        print(n + star)
    print(f"\nCurrently configured: GEMINI_MODEL={config.GEMINI_MODEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
