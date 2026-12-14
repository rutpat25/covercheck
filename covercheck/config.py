"""All settings for CoverCheck live here.

Every setting can be changed with an environment variable (or a line in your
.env file), so you never have to edit code to switch models or tweak limits.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional: it just loads your .env file if it exists
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # downloaded PDFs (not committed to git)
PROCESSED_DIR = DATA_DIR / "processed"  # parsed sections (not committed, rebuilt any time)
INDEX_DIR = Path(_env("COVERCHECK_INDEX_DIR", str(DATA_DIR / "index")))  # the search index (committed, so the app can load it)
RESULTS_DIR = ROOT / "evals" / "results"

# ---------------------------------------------------------------------------
# Source documents: the four parts of the Medicare NCD Manual (Pub. 100-03, Ch. 1)
# Primary URL is cms.gov; the second URL is the HHS guidance mirror.
# ---------------------------------------------------------------------------
NCD_PARTS = {
    "part1": {
        "label": "Part 1 (Sections 10 - 80.12)",
        "urls": [
            "https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/ncd103c1_Part1.pdf",
            "https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/CMS/ncd103c1_part1.pdf",
        ],
    },
    "part2": {
        "label": "Part 2 (Sections 90 - 160.x)",
        "urls": [
            "https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/ncd103c1_Part2.pdf",
            "https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/CMS/ncd103c1_part2.pdf",
        ],
    },
    "part3": {
        "label": "Part 3 (Sections 170 - 190.x)",
        "urls": [
            "https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/ncd103c1_Part3.pdf",
            "https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/CMS/ncd103c1_part3.pdf",
        ],
    },
    "part4": {
        "label": "Part 4 (Sections 200 - 310.1)",
        "urls": [
            "https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/ncd103c1_Part4.pdf",
            "https://www.hhs.gov/guidance/sites/default/files/hhs-guidance-documents/CMS/ncd103c1_part4.pdf",
        ],
    },
}

# Where users can look up LOCAL rules (LCDs) for their state. We link to it,
# we do not copy LCD text (see docs/DECISIONS.md, decision 1).
LCD_STATE_REPORT_URL = (
    "https://www.cms.gov/medicare-coverage-database/reports/"
    "local-coverage-final-lcds-state-report.aspx"
)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_MAX_CHARS = int(_env("COVERCHECK_CHUNK_MAX_CHARS", "1500"))
CHUNK_OVERLAP_CHARS = int(_env("COVERCHECK_CHUNK_OVERLAP_CHARS", "200"))

# ---------------------------------------------------------------------------
# Embeddings ("fastembed" for real use, "hash" for offline tests only)
# ---------------------------------------------------------------------------
EMBEDDER = _env("COVERCHECK_EMBEDDER", "fastembed")
EMBED_MODEL = _env("COVERCHECK_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = int(_env("COVERCHECK_TOP_K", "6"))            # chunks sent to the LLM
CANDIDATES = int(_env("COVERCHECK_CANDIDATES", "50"))  # per retriever, before fusion
RRF_K = int(_env("COVERCHECK_RRF_K", "60"))
# If the best semantic match is weaker than this, we say "no national policy
# found" WITHOUT calling the LLM. Tune it with evals/run_retrieval_eval.py.
MIN_SIMILARITY = float(_env("COVERCHECK_MIN_SIMILARITY", "0.50"))
INCLUDE_RETIRED = _env("COVERCHECK_INCLUDE_RETIRED", "false").lower() == "true"

# ---------------------------------------------------------------------------
# LLM ("gemini" or "groq" or "fake" for offline tests)
# ---------------------------------------------------------------------------
LLM_PROVIDER = _env("COVERCHECK_LLM_PROVIDER", "gemini")
GEMINI_API_KEY = _env("GEMINI_API_KEY")
# Model names change often. Run `python scripts/list_models.py` and paste an
# exact ID here (or in .env) if this default stops working.
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-flash-latest")
GROQ_API_KEY = _env("GROQ_API_KEY")
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")
# Leave temperature unset by default: newer Gemini models recommend their default.
LLM_TEMPERATURE = _env("COVERCHECK_TEMPERATURE")
LLM_MAX_RETRIES = int(_env("COVERCHECK_LLM_MAX_RETRIES", "3"))

# ---------------------------------------------------------------------------
# App limits (protect your free quota)
# ---------------------------------------------------------------------------
MAX_QUESTIONS_PER_SESSION = int(_env("COVERCHECK_MAX_QUESTIONS_PER_SESSION", "20"))
