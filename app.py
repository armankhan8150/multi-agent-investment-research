"""
AI Investment Due Diligence System — Streamlit UI
==================================================
Modern, professional interface for client presentations.
Hierarchical multi-agent system powered by CrewAI + Gemini.
"""

import html
import os
import re
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from run_store import RunStore

load_dotenv()

# ─── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="AI Investment Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Result store (background thread writes here) ─────────────────────────────
# Streamlit re-executes this whole script on every rerun, so a plain
# `_RESULT_STORE = {}` at module level would be rebuilt empty every 3 seconds
# while the worker thread kept writing into the dict from the run that started
# it -- the finished result would never be visible to the UI.
# st.cache_resource returns one object for the life of the process instead.
@st.cache_resource
def get_result_store() -> RunStore:
    """Bounded, thread-safe process-wide store keyed by each session's run ID."""
    return RunStore()


@st.cache_resource
def get_analysis_executor() -> ThreadPoolExecutor:
    """Limit simultaneous analyses to avoid unbounded API calls and worker threads."""
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="investment-analysis")

# ─── Session state defaults ───────────────────────────────────────────────────
for _k, _v in {
    "run_id": None,
    "analyzing": False,
    "start_time": None,
    "completed_tasks": 0,
    "result": None,
    "error": None,
    "company": "",
    "pdf_bytes": None,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ─── Constants ────────────────────────────────────────────────────────────────

# ─── Helper functions ─────────────────────────────────────────────────────────

def check_keys() -> dict:
    return {
        "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "TAVILY_API_KEY": bool(os.getenv("TAVILY_API_KEY", "").strip()),
    }

# Mirrors _check_connectivity() in main.py. A DNS failure otherwise surfaces as
# a raw "[Errno 11001] getaddrinfo failed" after several minutes of retries, and
# CrewAI's failure dump prints tool objects (including API keys) along with it.
API_HOSTS = ["generativelanguage.googleapis.com", "api.tavily.com"]


@st.cache_data(ttl=30, show_spinner=False)
def check_connectivity() -> list:
    """Return the API hosts that fail DNS resolution.

    Cached for 30s: the loading screen reruns every 3 seconds, and an
    uncached lookup would fire on every one of those reruns.
    """
    unreachable = []
    for host in API_HOSTS:
        try:
            socket.getaddrinfo(host, 443)
        except socket.gaierror:
            unreachable.append(host)
    return unreachable

def get_recommendation(text: str):
    """Return (label, hex_color, emoji) from report text."""
    t = text.upper()
    m = re.search(r"RECOMMENDATION:\s*(BUY|HOLD|AVOID)\s*\|", t)
    if m:
        rec = m.group(1)
        return rec, {"BUY": "#10B981", "HOLD": "#F59E0B", "AVOID": "#EF4444"}.get(rec, "#6B7280"), \
               {"BUY": "🟢", "HOLD": "🟡", "AVOID": "🔴"}.get(rec, "⚪")
    return "REVIEW", "#6B7280", "⚪"

# Agents sometimes emit literal HTML inside Markdown -- most often <br> inside
# a table cell. st.markdown() escapes it (unsafe_allow_html is deliberately NOT
# enabled for model output, which can carry text scraped from the open web), so
# it shows up as the characters "<br>". A Markdown table cell cannot contain a
# real newline, so inside tables the break becomes a middot separator.
_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_TAG_RE = re.compile(
    r"</?(?:div|span|p|b|i|u|em|strong|small|font|table|thead|tbody|tfoot|"
    r"tr|td|th|ul|ol|li|a|img|hr|pre|code|script|style|iframe)\b[^>]*>",
    re.IGNORECASE,
)


def clean_report_markdown(text: str) -> str:
    """Make agent-authored Markdown render correctly in st.markdown()."""
    if not text:
        return text
    cleaned = []
    for line in text.splitlines():
        separator = " · " if line.lstrip().startswith("|") else "\n"
        line = _BR_RE.sub(separator, line)
        cleaned.append(_TAG_RE.sub("", line))
    return "\n".join(cleaned)


def extract_field(text: str, field: str) -> str:
    """Pull `field` out of the report's trailing summary line.

    A colon is required and the LAST match wins. Without both guards this
    matches ordinary prose -- "a Moderate Risk grade and a Strong Moat rating"
    yields RISK GRADE -> "AND" and MOAT -> "RATING", because both labels occur
    there before the real summary line.
    """
    found = re.findall(rf'{re.escape(field)}\s*:\s*\**\s*([A-Z]+)\b', text.upper())
    return found[-1] if found else "N/A"

def format_duration(seconds: float) -> str:
    """Format an actual elapsed duration without implying a completion estimate."""
    total = max(int(seconds), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def agent_progress_statuses(completed_tasks: int) -> list[tuple[str, str, str]]:
    """Map completed crew tasks to the agents' current workflow states."""
    completed = min(max(completed_tasks, 0), 7)
    workers = [
        ("Market Intelligence Analyst", "📊", 0, 1),
        ("Financial Data Analyst", "💰", 1, 2),
        ("Risk Assessment Specialist", "⚠️", 2, 3),
        ("Competitive Intelligence Analyst", "🏆", 3, 4),
        ("Source Evidence Auditor", "🔎", 5, 6),
    ]
    statuses = []
    for label, icon, active_at, complete_at in workers:
        if completed >= complete_at:
            status = "Complete"
        elif completed == active_at:
            status = "Working…"
        else:
            status = "Waiting"
        statuses.append((label, icon, status))

    if completed >= 7:
        manager_status = "Complete"
    elif completed in (4, 6):
        manager_status = "Working…"
    else:
        manager_status = "Waiting"
    statuses.append(("Investment Research Director", "📋", manager_status))
    return statuses


def _run_crew_thread(
    company: str,
    run_id: str,
    store: RunStore,
    started_at: float,
) -> None:
    """Run one analysis outside the Streamlit script thread."""
    try:
        from crew import InvestmentResearchCrew

        def on_task_completed(completed_tasks: int) -> None:
            store.put(
                f"{run_id}:progress",
                {"completed_tasks": completed_tasks},
            )

        crew_runner = InvestmentResearchCrew(company)
        crew_runner.task_progress_callback = on_task_completed
        result = crew_runner.run()
        completed_at = datetime.now().astimezone()
        result["completed_at"] = completed_at.strftime("%Y-%m-%d %H:%M:%S %z")
        result["duration_seconds"] = time.perf_counter() - started_at
        store.put(run_id, {"ok": True, "data": result})
    except Exception as exc:
        message = str(exc)
        for key_name in ("GEMINI_API_KEY", "TAVILY_API_KEY"):
            secret = os.getenv(key_name)
            if secret:
                message = message.replace(secret, "[redacted]")
        store.put(run_id, {"ok": False, "error": message})

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* ── Background ── */
.stApp {
    background: radial-gradient(ellipse at top left, #0D1829 0%, #080E1A 60%, #0A0D16 100%);
}

/* ── Layout ── */
.block-container { padding: 1.5rem 2.5rem !important; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1829 0%, #080E1A 100%) !important;
    border-right: 1px solid #1A2740;
}
[data-testid="stSidebar"] p { color: #94A3B8; font-size: 0.85rem; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F1F5F9 !important; }
[data-testid="stSidebar"] .stMarkdown a { color: #60A5FA; }

/* ── Text Input ── */
.stTextInput > div > div > input {
    background: #0F1A2E !important;
    color: #F1F5F9 !important;
    border: 2px solid #1E3A5F !important;
    border-radius: 12px !important;
    font-size: 1.05rem !important;
    padding: 0.9rem 1.2rem !important;
    transition: border-color 0.25s, box-shadow 0.25s;
    caret-color: #3B82F6;
}
.stTextInput > div > div > input:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 4px rgba(59,130,246,0.12) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder { color: #4B5A6E !important; }
.stTextInput label { color: #64748B !important; }

/* ── Primary Button ── */
.stButton > button {
    background: linear-gradient(135deg, #1D4ED8 0%, #3B82F6 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 1.5rem !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
    width: 100%;
    box-shadow: 0 4px 15px rgba(59,130,246,0.25);
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(59,130,246,0.45) !important;
}
.stButton > button:disabled {
    background: #1E2D45 !important;
    color: #4B5563 !important;
    transform: none !important;
    box-shadow: none !important;
}

/* ── Download Button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #065F46, #059669) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    width: 100%;
    box-shadow: 0 4px 15px rgba(5,150,105,0.25);
}
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(5,150,105,0.4) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0F1A2E !important;
    border-radius: 12px !important;
    padding: 5px !important;
    gap: 3px !important;
    border: 1px solid #1E3A5F !important;
}
.stTabs [data-baseweb="tab"] {
    color: #64748B !important;
    background: transparent !important;
    border-radius: 9px !important;
    padding: 9px 20px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    color: #F1F5F9 !important;
    background: #1E3A5F !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3) !important;
}

/* ── Progress Bar ── */
.indeterminate-progress {
    background: #1E2D45;
    border-radius: 5px;
    height: 8px;
    overflow: hidden;
    position: relative;
}
.indeterminate-progress span {
    animation: progress-sweep 1.7s ease-in-out infinite;
    background: linear-gradient(90deg, #2563EB, #60A5FA, #A78BFA);
    border-radius: 5px;
    height: 100%;
    position: absolute;
    width: 35%;
}
@keyframes progress-sweep {
    from { left: -35%; }
    to { left: 100%; }
}

/* ── Alert boxes ── */
.stAlert {
    background: #0F1A2E !important;
    border-radius: 10px !important;
    border-left: 3px solid #3B82F6 !important;
}

/* ── Markdown headings in results ── */
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4 { color: #F1F5F9 !important; }
.stMarkdown p  { color: #CBD5E1 !important; line-height: 1.7; }
.stMarkdown li { color: #CBD5E1 !important; }
.stMarkdown strong { color: #F1F5F9 !important; }
.stMarkdown code {
    background: #1E3A5F !important;
    color: #60A5FA !important;
    border-radius: 4px;
    padding: 1px 5px;
}
.stMarkdown blockquote {
    border-left: 3px solid #3B82F6;
    padding-left: 1rem;
    color: #94A3B8 !important;
}

/* ── Markdown tables ──
   Without these, cells inherit Streamlit's default text colour, which is
   near-invisible on this dark background. Only <strong> was styled, which is
   why bold labels looked fine and every other cell did not. */
.stMarkdown table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.9rem 0;
    font-size: 0.85rem;
    background: rgba(15, 32, 53, 0.45);
}
.stMarkdown thead tr th {
    background: #16304F !important;
    color: #F8FAFC !important;
    font-weight: 600 !important;
    text-align: left !important;
    border: 1px solid #2B4463 !important;
    padding: 0.6rem 0.75rem !important;
    line-height: 1.45;
}
.stMarkdown tbody tr td {
    color: #DDE7F2 !important;
    border: 1px solid #2B4463 !important;
    padding: 0.55rem 0.75rem !important;
    vertical-align: top;
    line-height: 1.6;
}
.stMarkdown tbody tr:nth-child(even) td { background: rgba(255, 255, 255, 0.035); }
.stMarkdown tbody tr:hover td          { background: rgba(96, 165, 250, 0.10); }
.stMarkdown td strong, .stMarkdown th strong { color: #FFFFFF !important; }
.stMarkdown td em, .stMarkdown td code       { color: #93C5FD !important; }
/* First column holds row labels -- keep it readable but not screaming. */
.stMarkdown tbody tr td:first-child { color: #F1F5F9 !important; font-weight: 500; }

/* ── Expander ── */
[data-testid="stExpander"] details > summary {
    background: #0F1A2E !important;
    border-radius: 10px !important;
    color: #F1F5F9 !important;
    border: 1px solid #1E3A5F !important;
}
[data-testid="stExpander"] details > summary p,
[data-testid="stExpander"] details > summary span,
[data-testid="stExpander"] details > summary svg {
    color: #F1F5F9 !important;
    fill: #F1F5F9 !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background: #0A1120 !important;
    border: 1px solid #1E3A5F !important;
    border-top: none !important;
}
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] li {
    color: #DDE7F2 !important;
}

/* ── Compact report-check panel ── */
.quality-check-panel {
    background: #101A2B;
    border: 1px solid #315078;
    border-left: 4px solid #60A5FA;
    border-radius: 10px;
    color: #DDE7F2;
    margin: 0.8rem 0;
    padding: 0.85rem 1rem;
}
.quality-check-panel.review { border-left-color: #F6AD55; }
.quality-check-panel.pass { border-left-color: #34D399; }
.quality-check-title { color: #F1F5F9; font-weight: 650; }
.quality-check-panel ul {
    color: #DDE7F2;
    margin: 0.45rem 0;
    padding-left: 1.25rem;
}
.quality-check-note {
    color: #AFC0D4;
    font-size: 0.82rem;
    line-height: 1.5;
    margin: 0.45rem 0 0;
}

/* ── Custom components ── */
.glow-card {
    background: linear-gradient(135deg, #0F1A2E, #0D1829);
    border: 1px solid #1E3A5F;
    border-radius: 16px;
    padding: 1.5rem;
    transition: border-color 0.3s, box-shadow 0.3s;
}
.glow-card:hover { border-color: #3B82F6; box-shadow: 0 0 25px rgba(59,130,246,0.1); }

.kpi-card {
    background: linear-gradient(135deg, #0F1A2E, #0D1829);
    border: 1px solid #1E3A5F;
    border-radius: 16px;
    padding: 1.4rem;
    text-align: center;
    height: 100%;
}

.agent-pill {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0.65rem 1rem;
    border-radius: 10px;
    margin: 5px 0;
    font-size: 0.9rem;
    font-weight: 500;
    transition: all 0.3s;
}
.agent-done    { background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.25); color: #34D399; }
.agent-active  { background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.3); color: #60A5FA; animation: pulse 2s infinite; }
.agent-waiting { background: rgba(15,26,46,0.6);    border: 1px solid #1E3A5F;              color: #4B5A6E; }

@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(59,130,246,0.2); }
    50%       { box-shadow: 0 0 0 6px rgba(59,130,246,0); }
}

.gradient-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #3B82F6 40%, #8B5CF6 60%, transparent);
    margin: 1.5rem 0;
    opacity: 0.4;
}

.feature-icon {
    font-size: 2.2rem;
    margin-bottom: 0.6rem;
    display: block;
}

.stat-num {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3B82F6, #8B5CF6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #080E1A; }
::-webkit-scrollbar-thumb { background: #1E3A5F; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #2563EB; }
</style>
""", unsafe_allow_html=True)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 0.5rem;'>
        <div style='font-size:2.5rem;'>📈</div>
        <div style='color:#F1F5F9;font-weight:700;font-size:1.1rem;'>Investment AI</div>
        <div style='color:#4B5A6E;font-size:0.75rem;'>Hierarchical Multi-Agent System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── API Status ──
    st.markdown("**🔑 API Status**")
    keys = check_keys()
    for name, ok in keys.items():
        icon  = "✅" if ok else "❌"
        label = "Connected" if ok else "Missing from .env"
        color = "#34D399" if ok else "#F87171"
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
            f'<span>{icon}</span>'
            f'<span style="color:{color};font-size:0.82rem;font-weight:500;">{name}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if not all(keys.values()):
        st.warning("Add missing keys to your `.env` file.")

    # ── Network Status ──
    offline_hosts = check_connectivity()
    net_icon  = "❌" if offline_hosts else "✅"
    net_color = "#F87171" if offline_hosts else "#34D399"
    net_label = "DNS lookup failed" if offline_hosts else "DNS resolves"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
        f'<span>{net_icon}</span>'
        f'<span style="color:{net_color};font-size:0.82rem;font-weight:500;">'
        f'API hosts · {net_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if offline_hosts:
        st.warning(
            "Cannot resolve: " + ", ".join(offline_hosts)
            + "\n\nCheck your connection, VPN/proxy, or firewall. "
              "This is a network problem, not a problem with the code."
        )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── System Info ──
    st.markdown("**🤖 System**")
    info_rows = [
        ("Process",  "Hierarchical"),
        ("Agents",   "1 Manager + 5 Specialists"),
        ("LLM",      "Gemini 3.5 Flash Lite"),
        ("Search",   "Tavily AI Search"),
        ("Tools",    "7 (3 built-in + 4 custom)"),
    ]
    for label, value in info_rows:
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;margin:5px 0;">'
            f'<span style="color:#64748B;font-size:0.82rem;">{label}</span>'
            f'<span style="color:#94A3B8;font-size:0.82rem;font-weight:500;">{value}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Quick examples ──
    st.markdown("**💡 Quick Examples**")
    example_companies = ["Tesla", "Apple", "NVIDIA", "Amazon", "Microsoft", "Google", "Meta"]
    cols = st.columns(2)
    for i, ex in enumerate(example_companies):
        with cols[i % 2]:
            if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                st.session_state.company = ex
                st.rerun()

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#1E3A5F;font-size:0.72rem;text-align:center;">'
        'Built with CrewAI · Gemini · Tavily · Streamlit</p>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# POLL: check if background thread finished
# ═══════════════════════════════════════════════════════════════════════════════
_result_store = get_result_store()

if st.session_state.analyzing:
    run_id = st.session_state.run_id
    store = _result_store.pop(run_id) if run_id else None
else:
    store = None

if store is not None:
    if st.session_state.run_id:
        _result_store.pop(f"{st.session_state.run_id}:progress")
    st.session_state.analyzing = False
    if store["ok"]:
        st.session_state.result = store["data"]
        st.session_state.error  = None
    else:
        st.session_state.error  = store["error"]
        st.session_state.result = None
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# SCREEN: LOADING
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.analyzing:
    company = st.session_state.company
    company_html = html.escape(company, quote=True)
    started_at = st.session_state.start_time
    elapsed = max(time.perf_counter() - started_at, 0) if started_at else 0
    elapsed_label = format_duration(elapsed)

    # ── Header ──
    st.markdown(f"""
    <div style="text-align:center;padding:2.5rem 0 1.5rem;">
        <div style="display:inline-flex;align-items:center;gap:10px;
                    background:rgba(59,130,246,0.1);border:1px solid rgba(59,130,246,0.2);
                    border-radius:50px;padding:0.4rem 1.2rem;margin-bottom:1.2rem;">
            <span style="width:8px;height:8px;background:#3B82F6;border-radius:50%;
                         animation:pulse 1.5s infinite;display:inline-block;"></span>
            <span style="color:#60A5FA;font-size:0.82rem;font-weight:600;letter-spacing:0.5px;">
                AGENTS RUNNING
            </span>
        </div>
        <h1 style="color:#F1F5F9;font-size:2.2rem;font-weight:800;margin-bottom:0.5rem;">
            Analyzing <span style="color:#3B82F6;">{company_html}</span>
        </h1>
        <p style="color:#64748B;font-size:0.95rem;">
            Six AI agents are researching the company and reviewing cited evidence.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Indeterminate progress with measured elapsed time ──
    _, col_mid, _ = st.columns([1, 3, 1])
    with col_mid:
        progress_event = (
            _result_store.pop(f"{st.session_state.run_id}:progress")
            if st.session_state.run_id
            else None
        )
        if progress_event is not None:
            st.session_state.completed_tasks = progress_event.get(
                "completed_tasks",
                st.session_state.completed_tasks,
            )
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
            <span style="color:#64748B;font-size:0.82rem;">Analysis is running</span>
            <span style="color:#60A5FA;font-weight:600;font-size:0.82rem;">
                Elapsed · {elapsed_label}
            </span>
        </div>
        <div class="indeterminate-progress"><span></span></div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        for label, icon, status in agent_progress_statuses(
            st.session_state.completed_tasks
        ):
            if status == "Complete":
                cls, status_icon = "agent-done", "✅"
            elif status == "Working…":
                cls, status_icon = "agent-active", "⟳"
            else:
                cls, status_icon = "agent-waiting", "○"
            st.markdown(f"""
            <div class="agent-pill {cls}">
                <span style="font-size:1.1rem;">{icon}</span>
                <span style="flex:1;">{label}</span>
                <span style="font-size:0.78rem;opacity:0.8;">{status_icon} {status}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        # ── Tip box ──
        st.markdown("""
        <div style="background:rgba(15,26,46,0.6);border:1px solid #1E3A5F;
                    border-radius:10px;padding:1rem 1.2rem;">
            <p style="color:#94A3B8;font-size:0.82rem;margin:0;line-height:1.6;">
                💡 <strong style="color:#F1F5F9;">What's happening:</strong>
                Four specialist agents search the web and run their analysis tools.
                The Manager Director synthesizes their findings, evaluates the draft
                for coverage, consistency, and evidence
                gaps, then revises the final BUY / HOLD / AVOID verdict.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Auto-refresh every 3 seconds to poll result store
    time.sleep(3)
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# SCREEN: RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.result is not None:
    result  = st.session_state.result
    company = st.session_state.company

    # Unpack result (dict or plain string)
    if isinstance(result, dict):
        final_text       = result.get("final", "")
        market_text      = result.get("market", "")
        financial_text   = result.get("financial", "")
        risk_text        = result.get("risk", "")
        competitive_text = result.get("competitive", "")
        timestamp        = result.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M"))
        completed_at     = result.get("completed_at")
        duration_seconds = result.get("duration_seconds")
    else:
        final_text       = str(result)
        market_text = financial_text = risk_text = competitive_text = ""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        completed_at = None
        duration_seconds = None

    rec_label, rec_color, rec_emoji = get_recommendation(final_text)
    risk_grade = extract_field(final_text, "RISK GRADE")
    moat       = extract_field(final_text, "MOAT")
    quality_check = result.get("quality_check") if isinstance(result, dict) else None
    if quality_check and quality_check.get("status") != "PASS":
        rec_label, rec_color, rec_emoji = "REVIEW", "#6B7280", "⚪"

    risk_colors = {"LOW": "#10B981", "MODERATE": "#F59E0B", "HIGH": "#EF4444", "CRITICAL": "#7C3AED"}
    # Grades emitted by the final review task: STRONG / MODERATE / WEAK / NONE
    moat_colors = {"STRONG": "#10B981", "MODERATE": "#F59E0B",
                   "WEAK": "#EF4444", "NONE": "#EF4444"}
    risk_color = risk_colors.get(risk_grade, "#6B7280")
    moat_color = moat_colors.get(moat, "#6B7280")
    if (
        isinstance(completed_at, str)
        and isinstance(duration_seconds, (int, float))
        and duration_seconds >= 0
    ):
        report_timing = (
            f"REPORT READY · {html.escape(completed_at)} · "
            f"COMPLETED IN {format_duration(duration_seconds)}"
        )
    else:
        report_timing = f"REPORT GENERATED · {html.escape(timestamp)}"

    # ── Report header ──
    st.markdown(f"""
    <div style="text-align:center;padding:2rem 0 1rem;">
        <div style="color:#64748B;font-size:0.8rem;letter-spacing:1px;margin-bottom:0.5rem;">
            📋 INVESTMENT DUE DILIGENCE REPORT · {report_timing}
        </div>
        <h1 style="color:#F1F5F9;font-size:2.5rem;font-weight:800;margin-bottom:0;letter-spacing:1px;">
            {html.escape(company.upper(), quote=True)}
        </h1>
        <div style="color:#64748B;font-size:0.85rem;margin-top:0.4rem;">
            Analyzed by 6 AI Agents · Hierarchical Multi-Agent System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    if quality_check:
        is_pass = quality_check.get("status") == "PASS"
        title = (
            "Report checks passed"
            if is_pass
            else "A few report checks need attention"
        )
        issues = quality_check.get("issues", [])
        issue_list = "".join(
            f"<li>{html.escape(str(issue))}</li>" for issue in issues
        )
        style = "pass" if is_pass else "review"
        st.markdown(
            f"""
            <div class="quality-check-panel {style}">
                <div class="quality-check-title">{title}</div>
                {"<ul>" + issue_list + "</ul>" if issue_list else ""}
                <p class="quality-check-note">
                    Link checks compare report citations with specialist notes.
                    The source audit below compares retrieved text, but neither check
                    guarantees that a claim is true.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    source_audit = result.get("source_audit", "") if isinstance(result, dict) else ""
    if source_audit:
        with st.expander("Source evidence audit", expanded=True):
            st.markdown(clean_report_markdown(source_audit))
    elif quality_check:
        st.caption("The source evidence audit was not returned for this run.")

    report_output = result.get("report_output", "") if isinstance(result, dict) else ""
    if report_output.startswith("⚠️"):
        st.warning(report_output)

    # ── KPI Cards ──
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-card" style="border-color:{rec_color}50;
             background:linear-gradient(135deg,#0F1A2E,{rec_color}0D);">
            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;
                        letter-spacing:1.5px;margin-bottom:0.6rem;">Recommendation</div>
            <div style="font-size:2.5rem;font-weight:800;color:{rec_color};line-height:1;">
                {rec_emoji}
            </div>
            <div style="font-size:1.6rem;font-weight:800;color:{rec_color};margin-top:0.2rem;">
                {rec_label}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;
                        letter-spacing:1.5px;margin-bottom:0.6rem;">Risk Grade</div>
            <div style="font-size:2rem;margin-bottom:0.2rem;">⚠️</div>
            <div style="font-size:1.6rem;font-weight:800;color:{risk_color};">{risk_grade}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;
                        letter-spacing:1.5px;margin-bottom:0.6rem;">Competitive Moat</div>
            <div style="font-size:2rem;margin-bottom:0.2rem;">🏰</div>
            <div style="font-size:1.6rem;font-weight:800;color:{moat_color};">{moat}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="kpi-card">
            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;
                        letter-spacing:1.5px;margin-bottom:0.6rem;">Analysis</div>
            <div style="font-size:2rem;margin-bottom:0.2rem;">🤖</div>
            <div style="font-size:1rem;font-weight:600;color:#60A5FA;">Multi-Agent</div>
            <div style="font-size:0.75rem;color:#4B5A6E;">6 AI Agents</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1.8rem;'></div>", unsafe_allow_html=True)

    # ── Tabs ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊  Market Analysis",
        "💰  Financial Analysis",
        "⚠️  Risk Assessment",
        "🏆  Competitive Intel",
        "📋  Full Report",
    ])

    def _show_analysis(text: str, fallback_msg: str):
        if text and len(text.strip()) > 20:
            st.markdown(clean_report_markdown(text))
        else:
            st.info(fallback_msg)
            if final_text:
                with st.expander("View Full Report"):
                    st.markdown(clean_report_markdown(final_text))

    with tab1:
        _show_analysis(market_text,
                       "Market analysis is embedded in the full report. See the **📋 Full Report** tab.")

    with tab2:
        _show_analysis(financial_text,
                       "Financial analysis is embedded in the full report. See the **📋 Full Report** tab.")

    with tab3:
        _show_analysis(risk_text,
                       "Risk assessment is embedded in the full report. See the **📋 Full Report** tab.")

    with tab4:
        _show_analysis(competitive_text,
                       "Competitive analysis is embedded in the full report. See the **📋 Full Report** tab.")

    with tab5:
        st.markdown(
            clean_report_markdown(final_text) if final_text
            else "*No report content available.*"
        )

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Action row ──
    safe_company = re.sub(r"[^A-Za-z0-9_-]+", "_", company).strip("_")[:80] or "company"
    stem = f"{safe_company}_due_diligence_{datetime.now().strftime('%Y%m%d')}"

    a1, a2, a3, a4 = st.columns([1.1, 1.1, 1, 1.8])

    with a1:
        if st.button("📄  Generate PDF", type="primary", use_container_width=True):
            try:
                from report_pdf import build_pdf
                with st.spinner("Building PDF…"):
                    st.session_state.pdf_bytes = build_pdf(
                        final_text, company, timestamp
                    )
            except ImportError:
                st.session_state.pdf_bytes = None
                st.error("PDF export needs ReportLab. Run: `pip install reportlab`")
            except Exception as exc:
                st.session_state.pdf_bytes = None
                st.error(f"Could not build the PDF: {exc}")

    with a2:
        if st.session_state.pdf_bytes:
            st.download_button(
                label="⬇️  Download PDF",
                data=st.session_state.pdf_bytes,
                file_name=f"{stem}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.button("⬇️  Download PDF", disabled=True, use_container_width=True,
                      help="Generate the PDF first")

    with a3:
        st.download_button(
            label="📝  .txt",
            data=final_text,
            file_name=f"{stem}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with a4:
        if st.button("🔄  New Analysis", use_container_width=True):
            st.session_state.result    = None
            st.session_state.company   = ""
            st.session_state.error     = None
            st.session_state.pdf_bytes = None
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# SCREEN: ERROR
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.error:
    _, col_mid, _ = st.columns([1, 3, 1])
    with col_mid:
        st.markdown("""
        <div style="text-align:center;padding:3rem 0 1rem;">
            <div style="font-size:3rem;">❌</div>
            <h2 style="color:#F87171;">Analysis Failed</h2>
        </div>
        """, unsafe_allow_html=True)
        st.error(f"**Error:** {st.session_state.error}")
        st.markdown("""
        **Common fixes:**
        - `getaddrinfo failed` / `Errno 11001` → DNS could not resolve the API hosts.
          Check your connection, disconnect any VPN or proxy, or switch DNS to `1.1.1.1`.
        - `401` / `invalid api key` → check `GEMINI_API_KEY` and `TAVILY_API_KEY` in `.env`
        - `503` / `UNAVAILABLE` / `high demand` → the model is overloaded on Google's side.
          Retries with backoff are automatic; if it still fails the spike is lasting longer
          than the retry window, so wait a few minutes and run it again.
        - `429` / `rate limit` → free-tier quota hit; wait, or lower `max_rpm` in `crew.py`
        - Otherwise, try a different company name
        """)
        if st.button("🔄  Try Again", use_container_width=True):
            st.session_state.error    = None
            st.session_state.result   = None
            st.session_state.analyzing = False
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# SCREEN: LANDING (default)
# ═══════════════════════════════════════════════════════════════════════════════
else:
    # ── Hero header ──
    st.markdown("""
    <div style="text-align:center;padding:3rem 0 2.5rem;">
        <div style="display:inline-block;background:rgba(59,130,246,0.08);
                    border:1px solid rgba(59,130,246,0.2);border-radius:50px;
                    padding:0.35rem 1.2rem;color:#60A5FA;font-size:0.78rem;
                    font-weight:600;letter-spacing:1.5px;margin-bottom:1.3rem;">
            ✦ HIERARCHICAL MULTI-AGENT AI SYSTEM
        </div>
        <h1 style="font-size:3.2rem;font-weight:800;color:#F1F5F9;line-height:1.15;margin-bottom:1rem;">
            AI-Powered Investment<br>
            <span style="background:linear-gradient(135deg,#3B82F6,#8B5CF6,#EC4899);
                         -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                Due Diligence
            </span>
        </h1>
        <p style="color:#94A3B8;font-size:1.05rem;max-width:560px;margin:0 auto 2rem;line-height:1.7;">
            5 specialized AI agents perform comprehensive investment research
            on any public company — market, financial, risk, and competitive analysis —
            in <strong style="color:#F1F5F9;">minutes, not weeks.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Search form ──
    _, col_form, _ = st.columns([1, 2, 1])
    with col_form:
        company_input = st.text_input(
            "company",
            value=st.session_state.company,
            placeholder="Enter company name or ticker (e.g. Tesla, TSLA, Apple...)",
            label_visibility="collapsed",
            max_chars=120,
        )

        keys          = check_keys()
        offline_hosts = check_connectivity()
        keys_ok       = all(keys.values())
        online        = not offline_hosts
        can_run       = keys_ok and online and bool(company_input.strip())

        if not keys_ok:
            btn_label = "🔍  Analyze Now  (set API keys first)"
        elif not online:
            btn_label = "🔍  Analyze Now  (no network connection)"
        else:
            btn_label = "🔍  Analyze Now"

        if st.button(btn_label, type="primary", disabled=not can_run, use_container_width=True):
            run_id = str(uuid.uuid4())
            started_at = time.perf_counter()
            st.session_state.run_id     = run_id
            st.session_state.analyzing  = True
            st.session_state.start_time = started_at
            st.session_state.company    = company_input.strip()
            st.session_state.result     = None
            st.session_state.error      = None
            st.session_state.pdf_bytes  = None
            st.session_state.completed_tasks = 0

            get_result_store().put(
                f"{run_id}:progress",
                {"completed_tasks": 0},
            )
            get_analysis_executor().submit(
                _run_crew_thread,
                company_input.strip(),
                run_id,
                get_result_store(),
                started_at,
            )
            st.rerun()

        if not keys_ok:
            missing = [k for k, v in keys.items() if not v]
            st.warning(f"⚠️  Missing in `.env`: {', '.join(missing)}")

        if not online:
            st.warning(
                f"🌐  Cannot reach {', '.join(offline_hosts)} — DNS lookup failed. "
                "Check your internet connection, VPN/proxy, or firewall, then reload."
            )

    # ── Gradient divider ──
    st.markdown("<div style='margin:3rem 0 1rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("<div style='margin:1rem 0;'></div>", unsafe_allow_html=True)

    # ── Feature cards ──
    st.markdown("""
    <div style="text-align:center;margin-bottom:1.5rem;">
        <span style="color:#64748B;font-size:0.82rem;text-transform:uppercase;letter-spacing:1.5px;">
            What Our AI Agents Analyze
        </span>
    </div>
    """, unsafe_allow_html=True)

    fc1, fc2, fc3, fc4 = st.columns(4)
    feature_cards = [
        ("📊", "Market Analysis",
         "Industry trends, macro factors, company news, growth drivers & market sizing"),
        ("💰", "Financial Health",
         "Revenue, margins, ratios (P/E, ROE, ROA, Debt/Equity), valuation vs. peers"),
        ("⚠️", "Risk Scoring",
         "5-dimension risk scorecard across Market, Financial, Operational, Regulatory & Competitive risk"),
        ("🏆", "Competitive Moat",
         "Competitor matrix, market share, strategic advantages & disruption threats"),
    ]
    for col, (icon, title, desc) in zip([fc1, fc2, fc3, fc4], feature_cards):
        with col:
            st.markdown(f"""
            <div class="glow-card" style="text-align:center;min-height:180px;">
                <span class="feature-icon">{icon}</span>
                <div style="color:#F1F5F9;font-weight:600;font-size:0.95rem;margin-bottom:0.5rem;">{title}</div>
                <div style="color:#64748B;font-size:0.8rem;line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Stats row ──
    st.markdown("<div style='margin:2rem 0;'></div>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    for col, num, label in zip(
        [s1, s2, s3, s4],
        ["5", "6", "~2-3 min", "BUY · HOLD · AVOID"],
        ["AI Agents", "Specialized Tools", "Est. Analysis Time", "Final Verdict"],
    ):
        with col:
            st.markdown(f"""
            <div style="text-align:center;padding:1.2rem;">
                <div class="stat-num">{num}</div>
                <div style="color:#64748B;font-size:0.82rem;margin-top:0.3rem;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── How it works ──
    st.markdown("<div style='margin:1rem 0;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)


