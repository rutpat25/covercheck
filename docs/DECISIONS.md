# Decision log

Every product has tradeoffs. This file records the important ones: what we chose, what we gave up, and when we would revisit it. Interviewers ask about exactly these.

## 1. National policies (NCDs) only in v1; local policies (LCDs) are linked, not copied

**Context.** Medicare coverage has two layers: national rules (NCDs) that apply everywhere, and local rules (LCDs) written by regional contractors. The CMS Coverage API serves full LCD text only after you accept the AMA, ADA and AHA license agreements, because LCDs and billing articles embed CPT codes. The CPT license forbids derivative works and commercial use without a separate AMA license.

**Decision.** v1 answers from the NCD Manual (a CMS publication available without a click-through license). For local rules, the app links to CMS's own "LCDs by state" report.

**Tradeoff.** Some services have only local rules, so v1 says "no national policy found" for them. That is honest, but less complete.

**Revisit when.** A user accepts the license in-app and the text is fetched live for that user, never stored or redistributed (v2), or the project gets a proper CPT license.

## 2. Use the NCD Manual PDFs, not the Coverage API, as the v1 data source

**Why.** The four PDFs have stable public URLs, are revised by CMS (most recently in 2026), and every policy has a section number ("240.4") that makes a natural, human-checkable citation. The API's field-level documentation is only available through its Swagger UI, and the endpoints that would matter most for v2 (LCDs, articles) require the license token.

**Cost.** PDF parsing is fiddly (wrapped headings, table of contents duplicates). We handle it with one rule (a real heading is followed by a "(Rev." line) and unit tests on a fixture.

## 3. numpy instead of a vector database

**Why.** The index is a few thousand chunks. An exact numpy dot product takes milliseconds, costs nothing, has no server to keep alive, and ships inside the repo so the deployed app starts instantly.

**Revisit when.** More than about 100k chunks (for example after adding LCDs and articles for every state), or when several apps need to share one index. Qdrant Cloud's free tier or Supabase pgvector are the upgrade path; `Retriever` is the only class that would change.

## 4. Hybrid search (BM25 keywords + embeddings), merged with Reciprocal Rank Fusion

**Why.** Billing staff type acronyms and codes ("LDCT", "AHI", "TAVR", "240.4"). Embeddings blur those; keyword search nails them. Embeddings catch paraphrases ("breathing machine for sleep apnea"). RRF combines both without tuning weights. `evals/run_retrieval_eval.py` compares all three modes so the choice is backed by numbers, not taste.

## 5. Section-aware chunks with a context header

**Why.** NCDs are structured as A. General, B. Covered, C. Non-covered, D. Other. Cutting at those headings keeps "covered" and "not covered" text apart, which directly reduces wrong verdicts. Each chunk is embedded with a header such as "NCD 240.4 CPAP ... | B. Nationally Covered Indications", so a chunk that only says "AHI of 15 or more" still knows it is about CPAP.

## 6. Abstain before calling the LLM when nothing relevant is found

**Why.** If the best match is weak, the honest answer is "no national policy found", and asking the LLM anyway invites a confident guess and burns free quota. The threshold (`COVERCHECK_MIN_SIMILARITY`) is tuned from the eval, set slightly below the lowest score of any real in-scope question, so real questions are not refused.

## 7. Structured JSON answers, and every claim must cite a retrieved source

**Why.** A JSON answer (verdict, criteria, documentation checklist, limits, citations) maps straight onto the UI and makes evals automatic. After the model answers, code checks every citation against the sources it was actually given and deletes any claim that cites something else. A verdict with no valid citation is downgraded to "unclear". The UI shows warnings instead of hiding them.

## 8. Block patient identifiers before anything leaves the app

**Why.** The tool never needs to know who the patient is, and free AI tiers may use inputs to improve their models. A regex guard based on HIPAA's Safe Harbor identifiers blocks names with titles, dates, phone numbers, emails, SSNs, Medicare IDs, record numbers and street addresses. It is a safety net, so the UI also tells users not to enter identifiers.

## 9. Two free LLM providers behind one interface

**Why.** Free tiers change often (Google cut Gemini free quotas sharply in December 2025, and model names get retired). Gemini is the default; Groq is a one-line switch in `.env`. Temperature is left at the model's default because newer Gemini models recommend it.

## 10. Streamlit Community Cloud for hosting

**Why.** Free, deploys from GitHub in a few clicks, fine for a demo. **Cost:** apps sleep after a period without visitors and take a short while to wake up. The README tells visitors to expect this.
