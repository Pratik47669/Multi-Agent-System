import os
import re
import time
import streamlit as st

try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ[k] = v.strip()
except Exception:
    pass

from agents import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    extract_text,
    invoke_with_provider_fallback,
    writer_chain,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Mind · AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #e8e4dc;
}

.stApp {
    background: #0a0a0f;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(255,140,50,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(255,80,30,0.08) 0%, transparent 55%);
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1200px; }

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
    position: relative;
}
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #ff8c32;
    margin-bottom: 1rem;
    opacity: 0.9;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.8rem, 6vw, 5rem);
    font-weight: 800;
    line-height: 1.0;
    letter-spacing: -0.03em;
    color: #f0ebe0;
    margin: 0 0 1rem;
}
.hero h1 span {
    color: #ff8c32;
}
.hero-sub {
    font-size: 1.05rem;
    font-weight: 300;
    color: #a09890;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.65;
}

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,140,50,0.3), transparent);
    margin: 2rem 0;
}

/* ── Input card ── */
.input-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,140,50,0.15);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    backdrop-filter: blur(8px);
}

/* ── Streamlit input overrides ── */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,140,50,0.25) !important;
    border-radius: 10px !important;
    color: #f0ebe0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextInput > div > div > input:focus {
    border-color: #ff8c32 !important;
    box-shadow: 0 0 0 3px rgba(255,140,50,0.12) !important;
}
.stTextInput > label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #ff8c32 !important;
    font-weight: 500 !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #ff8c32 0%, #ff5a1a 100%) !important;
    color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 2.2rem !important;
    cursor: pointer !important;
    transition: transform 0.15s, box-shadow 0.15s, opacity 0.15s !important;
    box-shadow: 0 4px 20px rgba(255,140,50,0.3) !important;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(255,140,50,0.4) !important;
    opacity: 0.95 !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Pipeline step cards ── */
.step-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s;
}
.step-card.active {
    border-color: rgba(255,140,50,0.4);
    background: rgba(255,140,50,0.04);
}
.step-card.done {
    border-color: rgba(80,200,120,0.3);
    background: rgba(80,200,120,0.03);
}
.step-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    border-radius: 14px 0 0 14px;
    background: rgba(255,255,255,0.05);
    transition: background 0.3s;
}
.step-card.active::before { background: #ff8c32; }
.step-card.done::before   { background: #50c878; }

.step-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.3rem;
}
.step-num {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    color: #ff8c32;
    opacity: 0.7;
}
.step-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #f0ebe0;
}
.step-status {
    margin-left: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
}
.status-waiting  { color: #555; }
.status-running  { color: #ff8c32; }
.status-done     { color: #50c878; }

/* ── Result panels ── */
.result-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-top: 1rem;
    margin-bottom: 1.5rem;
}
.result-panel-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #ff8c32;
    margin-bottom: 1rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid rgba(255,140,50,0.15);
}
.result-content {
    font-size: 0.92rem;
    line-height: 1.8;
    color: #cdc8bf;
    white-space: pre-wrap;
    font-family: 'DM Sans', sans-serif;
}

/* ── Report & feedback panels ── */
.report-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,140,50,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-top: 1rem;
}
.feedback-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(80,200,120,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-top: 1rem;
}
.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
    padding-bottom: 0.7rem;
}
.panel-label.orange {
    color: #ff8c32;
    border-bottom: 1px solid rgba(255,140,50,0.15);
}
.panel-label.green {
    color: #50c878;
    border-bottom: 1px solid rgba(80,200,120,0.15);
}

/* ── Progress text ── */
.stSpinner > div { color: #ff8c32 !important; }

/* ── Expander ── */
details summary {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    color: #a09890 !important;
    letter-spacing: 0.1em !important;
    cursor: pointer;
}

/* ── Section heading ── */
.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #f0ebe0;
    margin: 2rem 0 1rem;
}

/* ── Toast-style notice ── */
.notice {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #605850;
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.08em;
}
</style>
""", unsafe_allow_html=True)


# ── Helper: format API / pipeline errors cleanly ──────────────────────────────
def _format_pipeline_error(stage: str, exc: Exception) -> str:
    msg = str(exc)
    lower = msg.lower()
    if isinstance(exc, ValueError):
        return f"{stage} configuration error: {msg}"
    if "tavily" in lower:
        return f"{stage} web search error: {msg[:240]}"
    if "402" in msg or "billing" in lower or "insufficient_quota" in lower or "credits" in lower:
        return (
            f"{stage} failed due to provider billing/quota limits "
            f"({type(exc).__name__}: {msg[:200]}). "
            "Check your API credits or switch providers in Streamlit Secrets / .env."
        )
    if "429" in msg or "rate_limit" in lower or "rate limit" in lower or "resource_exhausted" in lower or "quota" in lower:
        return f"{stage} hit a temporary API rate/quota limit ({type(exc).__name__}: {msg[:200]}). Please wait a moment and try again."
    if "401" in msg or "invalid_api_key" in lower or "authentication" in lower or "unauthorized" in lower:
        return f"{stage} failed authentication. Verify your API key in Streamlit Secrets or .env."
    if "timeout" in lower or "connection" in lower:
        return f"{stage} encountered a network/timeout error. Please try again."
    return f"{stage} failed ({type(exc).__name__}): {msg[:300]}"


def _run_stage(stage_name: str, spinner_text: str, fn, *, non_fatal: bool = False):
    with st.spinner(spinner_text):
        last_exc = None
        for attempt in range(2):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt == 0 and "tool_use_failed" in str(exc):
                    continue
                break
        formatted = _format_pipeline_error(stage_name, last_exc)
        if non_fatal:
            st.session_state.warning = (
                f"{formatted} Showing the generated research report without critic review."
            )
            return None
        st.session_state.running = False
        st.session_state.done = False
        st.session_state.error = formatted
        st.rerun()


# ── Session state init ────────────────────────────────────────────────────────
for key in ("results", "running", "done", "error", "warning"):
    if key not in st.session_state:
        if key == "results":
            st.session_state[key] = {}
        elif key in ("error", "warning"):
            st.session_state[key] = None
        else:
            st.session_state[key] = False


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Multi-Agent AI System</div>
    <h1>Research <span>Mind</span></h1>
    <p class="hero-sub">
        Four specialized AI agents collaborate — searching, scraping, writing,
        and critiquing — to deliver a polished research report on any topic.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    topic = st.text_input(
        "Research Topic",
        placeholder="e.g. Quantum computing breakthroughs in 2025",
        key="topic_input",
        label_visibility="visible",
    )
    run_btn = st.button("⚡  Run Research Pipeline", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Example chips
    st.markdown("""
    <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:1.5rem;">
        <span style="font-family:'DM Mono',monospace;font-size:0.68rem;color:#605850;letter-spacing:0.1em;">TRY →</span>
    """, unsafe_allow_html=True)
    examples = ["LLM agents 2025", "CRISPR gene editing", "Fusion energy progress"]
    for ex in examples:
        st.markdown(f"""
        <span style="
            background:rgba(255,255,255,0.04);
            border:1px solid rgba(255,255,255,0.08);
            border-radius:6px;
            padding:0.25rem 0.7rem;
            font-size:0.75rem;
            color:#a09890;
            font-family:'DM Sans',sans-serif;
            cursor:default;
        ">{ex}</span>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_pipeline:
    st.markdown('<div class="section-heading">Pipeline</div>', unsafe_allow_html=True)
    pipeline_placeholder = st.empty()


def render_pipeline_cards(results_dict: dict, active_step: str | None = None):
    steps = ["search", "reader", "writer", "critic"]

    def state_for(step: str) -> str:
        if step in results_dict:
            return "done"
        if active_step == step:
            return "running"
        if st.session_state.running and not active_step:
            for k in steps:
                if k not in results_dict:
                    return "running" if k == step else "waiting"
        return "waiting"

    def card_html(num: str, title: str, state: str, desc: str) -> str:
        status_map = {
            "waiting": ("WAITING", "status-waiting"),
            "running": ("● RUNNING", "status-running"),
            "done": ("✓ DONE", "status-done"),
        }
        label, cls = status_map.get(state, ("", ""))
        card_cls = {"running": "active", "done": "done"}.get(state, "")
        return (
            f'<div class="step-card {card_cls}">'
            f'<div class="step-header">'
            f'<span class="step-num">{num}</span>'
            f'<span class="step-title">{title}</span>'
            f'<span class="step-status {cls}">{label}</span>'
            f'</div>'
            f'<div style="font-size:0.82rem;color:#706860;margin-top:0.3rem;">{desc}</div>'
            f'</div>'
        )

    html = (
        card_html("01", "Search Agent", state_for("search"), "Gathers recent web information")
        + card_html("02", "Reader Agent", state_for("reader"), "Scrapes & extracts deep content")
        + card_html("03", "Writer Chain", state_for("writer"), "Drafts the full research report")
        + card_html("04", "Critic Chain", state_for("critic"), "Reviews & scores the report")
    )
    pipeline_placeholder.markdown(html, unsafe_allow_html=True)


render_pipeline_cards(st.session_state.results)


# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        st.session_state.results = {}
        st.session_state.error = None
        st.session_state.warning = None
        st.session_state.running = True
        st.session_state.done = False
        st.rerun()

if st.session_state.error:
    st.error(st.session_state.error)

if st.session_state.warning:
    st.warning(st.session_state.warning)

if st.session_state.running and not st.session_state.done:
    results = {}
    topic_val = st.session_state.topic_input

    # ── Step 1: Search ──
    render_pipeline_cards(results, active_step="search")

    def _step_search():
        def _invoke(provider):
            search_agent = build_search_agent(provider)
            sr = search_agent.invoke(
                {"messages": [("user", f"Find recent, reliable and detailed information about: {topic_val}. Include full source URLs.")]},
                {"recursion_limit": 12},
            )
            return extract_text(sr["messages"][-1])

        return invoke_with_provider_fallback(_invoke)

    results["search"] = _run_stage("Search Agent", "🔍  Search Agent is working…", _step_search)
    st.session_state.results = dict(results)

    # ── Step 2: Reader ──
    render_pipeline_cards(results, active_step="reader")

    def _step_reader():
        found_urls = list(dict.fromkeys(
            u.rstrip(".,;)]】>\"'") for u in re.findall(r"https?://[^\s\)\]>\"'】]+", results["search"])
        ))
        url_block = "\n".join(found_urls[:5]) if found_urls else results["search"][:2000]

        def _invoke(provider):
            reader_agent = build_reader_agent(provider)
            rr = reader_agent.invoke(
                {
                    "messages": [(
                        "user",
                        f"Based on the search about '{topic_val}', pick the single most relevant URL "
                        f"from the list below and call scrape_url once to extract deeper content.\n\n"
                        f"Candidate URLs:\n{url_block}",
                    )]
                },
                {"recursion_limit": 12},
            )
            return extract_text(rr["messages"][-1])

        return invoke_with_provider_fallback(_invoke)

    results["reader"] = _run_stage("Reader Agent", "📄  Reader Agent is scraping top resources…", _step_reader)
    st.session_state.results = dict(results)

    # ── Step 3: Writer ──
    render_pipeline_cards(results, active_step="writer")

    def _step_writer():
        research_combined = (
            f"SEARCH RESULTS:\n{results['search']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
        )
        return writer_chain.invoke({
            "topic": topic_val,
            "research": research_combined,
        })

    results["writer"] = _run_stage("Writer Chain", "✍️  Writer is drafting the report…", _step_writer)
    st.session_state.results = dict(results)

    # ── Step 4: Critic ──
    render_pipeline_cards(results, active_step="critic")

    def _step_critic():
        return critic_chain.invoke({
            "report": results["writer"]
        })

    critic_output = _run_stage(
        "Critic Chain",
        "🧐  Critic is reviewing the report…",
        _step_critic,
        non_fatal=True,
    )
    if critic_output is not None:
        results["critic"] = critic_output
        st.session_state.results = dict(results)

    render_pipeline_cards(results)
    st.session_state.running = False
    st.session_state.done = True
    st.rerun()


# ── Results display ───────────────────────────────────────────────────────────
r = st.session_state.results

if r:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Results</div>', unsafe_allow_html=True)

    # Raw outputs in expanders
    if "search" in r:
        with st.expander("🔍 Search Results (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Search Agent Output</div>'
                        f'<div class="result-content">{r["search"]}</div></div>', unsafe_allow_html=True)

    if "reader" in r:
        with st.expander("📄 Scraped Content (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Reader Agent Output</div>'
                        f'<div class="result-content">{r["reader"]}</div></div>', unsafe_allow_html=True)

    # Final report
    if "writer" in r:
        st.markdown("""
        <div class="report-panel">
            <div class="panel-label orange">📝 Final Research Report</div>
        """, unsafe_allow_html=True)
        st.markdown(r["writer"])   # render markdown natively
        st.markdown("</div>", unsafe_allow_html=True)

        # Download
        st.download_button(
            label="⬇  Download Report (.md)",
            data=r["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
        )

    # Critic feedback
    if "critic" in r:
        st.markdown("""
        <div class="feedback-panel">
            <div class="panel-label green">🧐 Critic Feedback</div>
        """, unsafe_allow_html=True)
        st.markdown(r["critic"])
        st.markdown("</div>", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind · Powered by LangChain multi-agent pipeline · Built with Streamlit
</div>
""", unsafe_allow_html=True)