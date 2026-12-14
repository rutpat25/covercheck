"""CoverCheck web app.  Run locally with:  streamlit run app.py"""

from __future__ import annotations

import csv
import html
import os
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud, secrets live in st.secrets. Copy them into
# environment variables BEFORE importing covercheck.config, which reads them.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:  # no secrets file locally: that's fine, .env is used instead
    pass

from covercheck import config  # noqa: E402
from covercheck.answer import Answer, ask, pdf_link  # noqa: E402
from covercheck.guards import check_question  # noqa: E402
from covercheck.index import load_index  # noqa: E402
from covercheck.llm import LLMError, get_llm  # noqa: E402
from covercheck.retrieve import Retriever  # noqa: E402

st.set_page_config(page_title="CoverCheck: Medicare coverage checker", page_icon="✅", layout="centered")

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"

VERDICT_STYLE = {  # verdict -> (accent color, label, icon)
    "covered": ("#16a34a", "Covered", "check"),
    "covered_with_conditions": ("#d97706", "Covered if conditions are met", "alert"),
    "not_covered": ("#dc2626", "Not covered nationally", "x"),
    "no_national_policy": ("#64748b", "No national policy found", "search"),
    "unclear": ("#6366f1", "Unclear from national policy", "question"),
    "blocked": ("#dc2626", "Question blocked", "lock"),
}
STATES = [
    "", "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
    "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA",
    "WV", "WI", "WY", "PR",
]
EXAMPLES = [  # (chip label, full question)
    ("😴  CPAP for sleep apnea", "Is CPAP covered for a patient with obstructive sleep apnea and an AHI of 22?"),
    ("🫁  Lung cancer screening",
     "Lung cancer screening CT for a 62-year-old who quit smoking 5 years ago, 30 pack-years"),
    ("⚡  TENS for back pain", "Is TENS covered for chronic low back pain?"),
]
esc = html.escape


@st.cache_resource(show_spinner="Loading the policy index...")
def load_retriever() -> Retriever:
    return Retriever(load_index())


@st.cache_resource(show_spinner=False)
def load_llm():
    return get_llm()


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24, max_entries=500)
def cached_answer(question: str) -> dict:
    """Same question twice = one LLM call. Saves free-tier quota."""
    a = ask(question, load_retriever(), load_llm())
    return {"answer": a}


def save_feedback(question: str, answer: Answer, vote: str) -> None:
    if answer.verdict == "blocked" or not check_question(question).ok:
        return  # never log text that might contain identifiers
    path = config.DATA_DIR / "feedback.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "vote", "verdict", "citations", "question"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), vote, answer.verdict,
                    " ".join(answer.citations), question])


# ---------------------------------------------------------------- UI pieces

def inject_css() -> None:
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")


def _fmt(n) -> str:
    return f"{n:,}" if isinstance(n, int) else esc(str(n))


def _ncd(source: str) -> str:
    return source.removeprefix("NCD").strip()


def render_hero(meta: dict) -> None:
    st.html(f"""
<div class="cc-hero">
  <div class="cc-badge"><span class="cc-dot"></span>Medicare NCD Manual &middot; answers with citations</div>
  <div class="cc-brand"><div class="cc-logo"></div><h1 class="cc-title">CoverCheck</h1></div>
  <p class="cc-sub">Check whether <b>Original Medicare</b> covers a service <b>nationally</b>, what criteria
  apply, and what documentation to gather before you submit. Every answer comes from the National
  Coverage Determinations Manual and cites its sources.</p>
  <div class="cc-stats">
    <div class="cc-stat"><span class="n">{_fmt(meta.get('n_ncds', '?'))}</span><span class="l">national policies indexed</span></div>
    <div class="cc-stat"><span class="n">{_fmt(meta.get('n_chunks', '?'))}</span><span class="l">policy passages searched</span></div>
    <div class="cc-stat"><span class="n">Section + page</span><span class="l">cited for every claim</span></div>
  </div>
</div>
<div class="cc-notice"><span class="cc-lock"></span><div><b>Keep it anonymous.</b> Do not enter patient names, dates of birth,
Medicare IDs or other identifiers. Describe the situation instead, e.g. <i>"67-year-old, AHI of 22,
daytime sleepiness"</i>.</div></div>
""")


def render_sidebar(meta: dict) -> None:
    built = str(meta.get("built_at", "?")).split("T")[0]
    with st.sidebar:
        st.html(f"""
<div class="cc-side-title"><div class="cc-logo"></div>About CoverCheck</div>
<div class="cc-side-card">
  <div class="cc-side-row"><span>Source</span><b>NCD Manual (100-03)</b></div>
  <div class="cc-side-row"><span>Index built</span><b>{esc(built)}</b></div>
  <div class="cc-side-row"><span>Policies</span><b>{_fmt(meta.get('n_ncds', '?'))} NCDs</b></div>
  <div class="cc-side-row"><span>Passages</span><b>{_fmt(meta.get('n_chunks', '?'))}</b></div>
  <div class="cc-side-row"><span>Model</span><b>{esc(str(config.LLM_PROVIDER))}</b></div>
</div>
<div class="cc-side-h">Not covered by this tool</div>
<div class="cc-tags"><span>Local LCDs</span><span>Medicare Advantage</span><span>Part D drugs</span>
<span>Pricing</span><span>Coding advice</span></div>
<p class="cc-side-note">A portfolio project for education. It is not billing, legal or medical advice;
always confirm with your Medicare contractor.</p>
""")


def loader_html() -> str:
    steps = ["Checking the question for identifiers", "Searching national coverage policies",
             "Matching coverage criteria", "Writing a cited answer"]
    rows = "".join(f'<div class="cc-step" style="--d:{i * 1.3:.1f}s"><i></i>{s}</div>' for i, s in enumerate(steps))
    return (f'<div class="cc-loader"><div class="cc-orbit"></div><div style="flex:1">'
            f'<div class="cc-steps">{rows}</div>'
            f'<div class="cc-skel"><span></span><span></span><span></span></div></div></div>')


def section(title: str, icon: str, count: int, done: int | None = None) -> None:
    right = f"{done}/{count} checked" if done is not None else str(count)
    bar = (f'<div class="cc-progress"><span style="width:{100 * done / count:.0f}%"></span></div>'
           if done is not None and count else "")
    st.html(f'<div class="cc-section"><span class="cc-sicon">{icon}</span><h3>{esc(title)}</h3>'
            f'<span class="cc-count">{right}</span></div>{bar}')


def checklist(items, prefix: str, qhash: int, container_key: str) -> None:
    keys = [f"{prefix}{qhash}_{i}" for i in range(len(items))]
    done = sum(bool(st.session_state.get(k)) for k in keys)
    title, icon = ("Coverage criteria", "✅") if prefix == "crit" else ("Documentation to gather before submitting", "📋")
    section(title, icon, len(items), done)
    with st.container(key=container_key):
        for k, it in zip(keys, items):
            st.checkbox(f"{it.text} *NCD {_ncd(it.source)}*", key=k)


def render_answer(a: Answer, state: str) -> None:
    color, label, icon = VERDICT_STYLE.get(a.verdict, ("#475467", a.verdict, "question"))
    chips = "".join(f'<span class="cc-chip">NCD {esc(_ncd(c))}</span>' for c in dict.fromkeys(a.citations))
    if a.latency_ms:
        chips += f'<span class="cc-chip muted">⚡ {a.latency_ms / 1000:.1f}s</span>'
    st.html(f"""
<div class="cc-verdict" style="--vc:{color}">
  <div class="cc-vicon ic-{icon}"></div>
  <div><div class="cc-vlabel">{esc(label)}</div><div class="cc-vtext">{esc(a.one_line_answer)}</div>
  {f'<div class="cc-chips">{chips}</div>' if chips else ''}</div>
</div>""")
    if a.verdict == "blocked":
        return

    if a.follow_up_question:
        st.info(f"**To be sure, I need to know:** {a.follow_up_question}", icon="💬")

    qhash = abs(hash(a.question))
    if a.coverage_criteria:
        checklist(a.coverage_criteria, "crit", qhash, "crit")
    if a.documentation_checklist:
        checklist(a.documentation_checklist, "doc", qhash, "docs")
    if a.limits_and_exclusions:
        section("Limits and exclusions", "🚫", len(a.limits_and_exclusions))
        lis = "".join(f"<li><div>{esc(it.text)}<em>NCD {esc(_ncd(it.source))}</em></div></li>"
                      for it in a.limits_and_exclusions)
        st.html(f'<ul class="cc-limits">{lis}</ul>')

    where = f" in <b>{esc(state)}</b>" if state else ""
    st.html(f'<div class="cc-local">📍<div>National rules only. Your Medicare contractor may add local rules '
            f'(LCDs){where}. <a href="{esc(config.LCD_STATE_REPORT_URL)}" target="_blank">'
            f'Check local coverage by state &rarr;</a></div></div>')

    if a.sources:
        section("Sources", "📚", len(a.sources))
        for h in a.sources:
            c = h.chunk
            sub = f" · {c.subsection}" if c.subsection else ""
            with st.expander(f"NCD {c.ncd_id}: {c.title}{sub}"):
                st.text(c.text)
                st.markdown(f"[Open in the NCD Manual (page {c.page}) ↗]({pdf_link(c.part, c.page)})")

    for w in a.warnings:
        st.warning(w)


# ---------------------------------------------------------------- page

def main() -> None:
    inject_css()

    try:
        retriever = load_retriever()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    meta = retriever.index.meta
    render_hero(meta)
    render_sidebar(meta)

    if "count" not in st.session_state:
        st.session_state.count = 0

    st.html('<div class="cc-label">Try an example</div>')
    with st.container(key="examples"):
        cols = st.columns(len(EXAMPLES))
        for col, (label, ex) in zip(cols, EXAMPLES):
            if col.button(label, width="stretch", help=ex):
                st.session_state.question = ex

    with st.form("ask"):
        question = st.text_area("Your question", key="question", height=110,
                                placeholder="e.g. Is a home sleep test covered to diagnose sleep apnea?")
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        state = c1.selectbox("State (optional, for the local-rules link)", STATES)
        submitted = c2.form_submit_button("Check coverage  →", type="primary", width="stretch")

    if submitted and question.strip():
        guard = check_question(question)
        if not guard.ok:
            # Checked here, before the cache, so identifiers are never cached, logged or sent anywhere.
            st.session_state.pop("last", None)
            st.error(guard.message, icon="🔒")
            st.stop()
        if st.session_state.count >= config.MAX_QUESTIONS_PER_SESSION:
            st.error("You reached the question limit for this session (it protects the free AI quota).")
            st.stop()
        st.session_state.count += 1
        loading = st.empty()
        loading.html(loader_html())
        try:
            st.session_state.last = (question, cached_answer(question)["answer"], state)
        except LLMError as exc:
            loading.empty()
            st.error(str(exc))
            st.stop()
        loading.empty()

    if "last" in st.session_state:
        q, a, s = st.session_state.last
        # A new key per question remounts the block so its entrance animation replays.
        with st.container(key=f"answer_{abs(hash(q)) % 10**8}"):
            render_answer(a, s)
            with st.container(key="feedback"):
                st.html('<div class="cc-label" style="margin-top:0">Was this answer helpful?</div>')
                c1, c2, _ = st.columns([1, 1, 3])
                if c1.button("👍  Helpful", width="stretch"):
                    save_feedback(q, a, "up")
                    st.toast("Thanks for the feedback!", icon="🎉")
                if c2.button("👎  Not helpful", width="stretch"):
                    save_feedback(q, a, "down")
                    st.toast("Thanks, logged so it can be fixed.", icon="📝")


main()
