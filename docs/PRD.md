# PRD: CoverCheck v1

**Author:** Rutwij | **Status:** v1 built, in user testing | **Last updated:** December 2026

## 1. Problem

Before a clinic orders a service for a patient with Original Medicare, someone (usually a billing or prior-authorization specialist) has to answer three questions: *Is this covered? Under what conditions? What has to be in the chart so the claim is paid?* Today that means searching the Medicare Coverage Database, opening long policy documents, and reading them line by line. When the documentation is missing, the claim is denied and the work is redone.

> Fill in from your interviews (section 9): how long a lookup takes, how often it happens per week, and what goes wrong.

## 2. Target user

**Primary:** billing and prior-authorization specialists at small and mid-size outpatient practices (pulmonology, cardiology, primary care) that bill Original Medicare.

**Not for (v1):** patients, physicians making clinical decisions, Medicare Advantage plan rules, Part D drugs.

## 3. Job to be done

"When a provider orders a service for a Medicare patient, help me confirm national coverage and know exactly what documentation to collect, so the claim is not denied and I do not spend 20 minutes reading policy."

## 4. Goals and non-goals

| Goals (v1) | Non-goals (v1) |
|---|---|
| Correct national verdict with the criteria that apply | Local LCD rules (linked, not answered) |
| A documentation checklist the user can tick off | Coding advice, pricing, payment amounts |
| Every claim traceable to an NCD section and page | Patient-specific clinical judgment |
| Says "no national policy found" instead of guessing | Storing any patient information |

## 5. User stories

1. As a billing specialist, I describe the service and the clinical situation and get a verdict in under 10 seconds.
2. I see the coverage criteria as a checklist, so I can compare them with the chart.
3. I see what documentation to gather before submitting.
4. I can open the exact policy page each statement came from, so I can trust it or prove it to a colleague.
5. If the national manual does not cover my question, the tool tells me so and points me to local rules.
6. If I accidentally paste a patient identifier, the tool stops me before anything is sent.

## 6. Requirements

**Functional**
- Free-text question; optional state (used for the local-rules link).
- Answer: verdict (covered, covered with conditions, not covered, no national policy, unclear), one-line answer, criteria, documentation checklist, limits, follow-up question when a needed detail is missing, sources with page links.
- Block questions that contain identifiers. Abstain when retrieval finds nothing relevant.

**Non-functional**
- $0 running cost on free tiers. p95 latency under 10 seconds.
- No patient data stored. Feedback log stores the question text only, and only after the PHI check passed.

## 7. Success metrics

**Offline (evals, see `evals/`)**

| Metric | Target |
|---|---|
| Retrieval hit@6 (right NCD reaches the model) | 90% or more |
| Verdict accuracy on labeled questions | 85% or more |
| Cites the right NCD | 90% or more |
| Citation validity (no claims removed) | 100% |
| Abstains on out-of-scope questions | 90% or more |
| Blocks identifiers before any AI call | 100% |
| p95 latency | under 10 s |

**Online (if piloted)**
- Time per coverage lookup, before vs after (goal: cut by half).
- Thumbs-up rate on answers (goal: 80% or more).
- North star: claims denied for missing documentation, among lookups done with CoverCheck.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Wrong "covered" answer leads to a denied claim | Citation validation, abstain threshold, "national rules only" banner, source links on every claim |
| Model invents a rule | Answers only from retrieved text; unsupported citations deleted; faithfulness judged in evals |
| Patient data sent to a free AI API | PHI guard before any call; UI warning; no storage |
| Licensing (CPT in local policies) | v1 uses the NCD Manual only; LCDs are linked (see DECISIONS.md #1) |
| Policy text goes stale | Index shows its build date; rebuild with one command; CMS revises the manual periodically |
| Free tier limits change | Two providers behind one interface; answer cache; per-session question cap |

## 9. Validation plan

Talk to 3 to 5 people who do billing or prior authorization (classmates' contacts, clinic front desks, LinkedIn). For each: watch them do one real lookup the old way, then with CoverCheck. Record time taken, where they hesitated, and what they did not trust. Write the findings back into sections 1 and 10.

## 10. Roadmap

- **v1 (now):** national NCDs, hybrid RAG, checklist, citations, PHI guard, evals.
- **v2:** local LCDs for the user's state, fetched live after the user accepts the license in-app; never stored.
- **v3:** upload a (de-identified) visit note and get a gap list: which criteria are met, which are missing, and what to add before submitting.

## 11. Open questions

- Do users want the verdict first, or the checklist first?
- Is "covered with conditions" clear enough, or should it say "covered if"?
- Which specialties have the most painful lookups?
