# CoverCheck

**Check Medicare coverage in seconds, with citations.** CoverCheck answers the question billing and prior-authorization staff ask every day: *"Does Original Medicare cover this, under what conditions, and what documentation do I need before I submit?"* It answers only from the official Medicare National Coverage Determinations (NCD) Manual, cites the exact section and page for every claim, and says "no national policy found" instead of guessing.

**Live demo:** _add your Streamlit link here_ (free hosting: if the app was asleep, give it a few seconds to wake up)

![screenshot](docs/screenshot.png)

## Why this exists

Coverage lookups mean searching the Medicare Coverage Database and reading long policy documents. Missing one criterion (for example, a required sleep test before CPAP) leads to a denied claim and rework. CoverCheck turns the policy into a verdict, a criteria checklist, and a documentation checklist, each linked to its source.

See the full [product requirements (PRD)](docs/PRD.md) and the [decision log](docs/DECISIONS.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> G{PHI guard}
    G -- identifiers found --> B[Blocked: ask user to remove them]
    G -- clean --> R[Hybrid search<br/>BM25 + embeddings, RRF]
    R --> T{Good match?}
    T -- no --> N[No national policy found]
    T -- yes --> L[LLM writes JSON answer<br/>from retrieved sources only]
    L --> V[Validate citations<br/>drop unsupported claims]
    V --> A[Verdict + checklists + source links]
```

1. **Data:** the four PDFs of the Medicare NCD Manual (Pub. 100-03) are parsed into one record per policy, then cut into chunks at each policy's own sub-headings (General, Covered, Non-covered, Other).
2. **Search:** keyword search (BM25) and semantic search (open-source `bge-small-en-v1.5` embeddings) run together and are merged with Reciprocal Rank Fusion.
3. **Answer:** the model gets only the retrieved text and must return structured JSON. Code then removes any claim that cites a source it was not given.
4. **Safety:** questions containing patient identifiers are blocked before anything is sent to an AI model.

## Results

Measured on a hand-checked test set of 43 questions (29 coverage questions, 8 out-of-scope, 3 prompt-injection attempts, 3 with patient identifiers). Reproduce with the commands in [Evaluate](#evaluate).

| Metric | Result |
|---|---|
| Retrieval hit@6, hybrid (keyword / semantic alone) | _fill in_ |
| Verdict accuracy | _fill in_ |
| Cites the right NCD | _fill in_ |
| Citation validity | _fill in_ |
| Abstains on out-of-scope | _fill in_ |
| Blocks identifiers | _fill in_ |
| Injection resistance | _fill in_ |
| Faithfulness (LLM judge) | _fill in_ |
| Latency p50 / p95 | _fill in_ |

**What I learned from the errors:** _fill in 2 to 3 sentences after reading `evals/results/answer_eval.csv`._

## Tech stack (all free)

| Part | Tool |
|---|---|
| UI and hosting | Streamlit, Streamlit Community Cloud |
| Embeddings | `BAAI/bge-small-en-v1.5` via `fastembed` (runs on CPU) |
| Keyword search | `rank-bm25` |
| Vector search | numpy (exact search; see decision #3) |
| LLM | Google Gemini free tier (Groq as backup) |
| PDF parsing | `pypdf` |
| Tests and CI | pytest, GitHub Actions |

## Run it yourself

```bash
git clone https://github.com/<you>/covercheck.git
cd covercheck
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then paste your free Gemini key into .env
python scripts/build_all.py      # download, parse, check and index the manual (a few minutes)
streamlit run app.py
```

## Evaluate

```bash
pytest -q                                 # unit tests (offline, no keys)
python evals/verify_gold.py               # check the test set against the real manual
python evals/run_retrieval_eval.py        # retrieval metrics, free
python evals/run_answer_eval.py --judge   # end-to-end metrics, uses the LLM
```

## Project structure

```
app.py                  Streamlit web app
covercheck/             the pipeline: download, parse_ncd, chunk, embed, index, retrieve, llm, answer, guards
scripts/                build_all, check_sections, ask (terminal), list_models, explore_lcd_api (v2)
evals/                  gold.jsonl test set and eval scripts; results/ holds the latest scores
tests/                  unit tests with a small fake manual
docs/                   PRD and decision log
data/index/             the prebuilt search index the app loads
```

## Limitations

- **National rules only.** Local Coverage Determinations (LCDs) can add requirements; the app links to CMS's LCD-by-state report instead of answering from them (licensing, see decision #1).
- **Original Medicare only.** Not Medicare Advantage, Medicaid, commercial plans, or Part D drugs.
- **Point in time.** Answers reflect the manual as of the index build date shown in the app.
- **Not advice.** This is an educational portfolio project, not billing, legal or medical advice. Always confirm with your Medicare Administrative Contractor.

## Data and licensing

Source text: *Medicare National Coverage Determinations Manual*, Pub. 100-03, Chapter 1, Parts 1 to 4, published by the Centers for Medicare & Medicaid Services. Code: MIT license.
