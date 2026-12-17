"""Campus Policy AI - AI-Powered College Policy Assistant (Streamlit UI).

Backend modules (src.cache, src.retriever, src.generator) are used unchanged.
"""
import html
from pathlib import Path

import streamlit as st

from src.cache import check_cache, add_to_cache
from src.retriever import retrieve_information
from src.generator import generate_answer

POLICY_FILE = Path(__file__).parent / "data" / "college_policy.txt"
MODEL_NAME = "qwen2.5:1.5b"
# Fallback relevance cut-off, only applied if the retriever returns scores
# and has not already filtered by its own threshold.
RELEVANCE_THRESHOLD = 0.30

QUICK_QUESTIONS = [
    "What is the minimum attendance requirement?",
    "What happens if my attendance is below 75%?",
    "What happens if I submit an assignment late?",
    "What is the college leave policy?",
]

st.set_page_config(page_title="Campus Policy AI", page_icon="🧠", layout="wide")

# ----------------------------------------------------------------- state
defaults = {
    "theme": "dark",
    "question_input": "",
    "hits": 0,
    "misses": 0,
    "result": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

# ----------------------------------------------------------------- theme
THEMES = {
    "dark": dict(bg="#0B1120", sidebar="#0F172A", card="#162032", border="#263248",
                 text="#F1F5F9", muted="#94A3B8", accent="#7C6CF6", accent_text="#FFFFFF",
                 input_bg="#0F172A", success="#34D399", warning="#FBBF24", danger="#F87171"),
    "light": dict(bg="#F5F7FB", sidebar="#FFFFFF", card="#FFFFFF", border="#D9DFEA",
                  text="#0F172A", muted="#475569", accent="#5B4CE0", accent_text="#FFFFFF",
                  input_bg="#FFFFFF", success="#15803D", warning="#B45309", danger="#B91C1C"),
}
T = THEMES[st.session_state.theme]

st.markdown(
    f"""
<style>
.stApp {{ background:{T['bg']}; color:{T['text']}; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:980px; padding-top:2rem; padding-bottom:4rem; }}
section[data-testid="stSidebar"] {{ background:{T['sidebar']}; border-right:1px solid {T['border']}; }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3,
.stApp div[data-testid="stMarkdownContainer"] {{ color:{T['text']}; }}
.muted {{ color:{T['muted']} !important; }}

/* buttons */
.stButton > button {{ background:{T['card']}; color:{T['text']}; border:1px solid {T['border']};
    border-radius:10px; padding:.55rem 1rem; text-align:left; font-weight:500; }}
.stButton > button:hover {{ border-color:{T['accent']}; color:{T['text']}; }}
.stButton > button p {{ color:inherit !important; }}
.stButton > button[kind="primary"] {{ background:{T['accent']}; color:{T['accent_text']};
    border:1px solid {T['accent']}; text-align:center; font-weight:600; }}
.stButton > button[kind="primary"] p {{ color:{T['accent_text']} !important; }}

/* input */
.stTextInput input {{ background:{T['input_bg']}; color:{T['text']}; border:1px solid {T['border']};
    border-radius:12px; padding:.9rem 1rem; font-size:1.05rem; }}
.stTextInput input::placeholder {{ color:{T['muted']}; opacity:1; }}
.stTextInput input:focus {{ border-color:{T['accent']}; box-shadow:0 0 0 1px {T['accent']}; }}
.stTextInput div[data-baseweb="input"], .stTextInput div[data-baseweb="base-input"] {{
    background:{T['input_bg']}; border-radius:12px; }}

/* expanders */
div[data-testid="stExpander"] {{ background:{T['card']}; border:1px solid {T['border']}; border-radius:12px; }}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * {{ color:{T['text']} !important; }}
div[data-testid="stExpander"] svg {{ fill:{T['text']}; color:{T['text']}; }}

/* cards */
.card {{ background:{T['card']}; border:1px solid {T['border']}; border-radius:14px; padding:1rem 1.15rem; }}
.card-label {{ color:{T['muted']}; font-size:.85rem; margin-bottom:.35rem; }}
.card-value {{ color:{T['text']}; font-size:1.05rem; font-weight:600; }}
.metric-value {{ color:{T['text']}; font-size:1.9rem; font-weight:700; line-height:1.2; }}
.badge {{ display:inline-block; padding:.25rem .75rem; border-radius:999px; font-size:.85rem; font-weight:600;
    color:{T['success']}; border:1px solid {T['success']}; }}
.pill {{ display:inline-block; padding:.3rem .8rem; border-radius:999px; font-weight:700; font-size:.9rem; }}
.pill-hit {{ color:{T['success']}; border:1px solid {T['success']}; }}
.pill-miss {{ color:{T['warning']}; border:1px solid {T['warning']}; }}
.answer {{ background:{T['card']}; border:1px solid {T['border']}; border-left:4px solid {T['accent']};
    border-radius:12px; padding:1rem 1.2rem; color:{T['text']}; line-height:1.6; white-space:pre-wrap; }}
.brand-title {{
    font-size: 3rem !important;
    font-weight: 800 !important;
    color: {T['text']} !important;
    margin: 0 !important;
    line-height: 1.15 !important;
    letter-spacing: -0.02em !important;
}}
.brand-sub {{ color:{T['muted']}; margin:.2rem 0 .8rem 0; font-size:1.05rem; }}
hr {{ border-color:{T['border']}; }}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------- helpers
def esc(x) -> str:
    return html.escape(str(x))


def card(label: str, value: str, value_class: str = "card-value"):
    st.markdown(
        f'<div class="card"><div class="card-label">{esc(label)}</div>'
        f'<div class="{value_class}">{esc(value)}</div></div>',
        unsafe_allow_html=True,
    )


def ollama_status():
    """Return (service_online, model_available) from the local Ollama install."""
    try:
        import ollama

        listing = ollama.list()
        models = listing["models"] if isinstance(listing, dict) else getattr(listing, "models", [])
        names = []
        for m in models:
            name = m.get("model") or m.get("name") if isinstance(m, dict) else (
                getattr(m, "model", None) or getattr(m, "name", None))
            if name:
                names.append(str(name))
        return True, any(n == MODEL_NAME or n.startswith(MODEL_NAME) for n in names)
    except Exception:
        return False, False


def parse_cache(res):
    """Normalise check_cache output to (hit, answer, similarity)."""
    if isinstance(res, dict):
        return (bool(res.get("hit", res.get("cache_hit", res.get("answer") is not None))),
                res.get("answer"), float(res.get("similarity", res.get("score", 0.0)) or 0.0))
    if isinstance(res, (tuple, list)):
        if len(res) == 3:
            a, b, c = res
            if isinstance(a, bool):
                return a, b, float(c or 0.0)
            return bool(b), a, float(c or 0.0)  # (answer, hit, sim) fallback
        if len(res) == 2:
            answer, sim = res
            return answer is not None, answer, float(sim or 0.0)
    return False, None, 0.0


def parse_chunks(res):
    """Normalise retriever output to a list of (text, score-or-None)."""
    chunks = []
    for item in res or []:
        if isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("chunk") or ""
            score = item.get("similarity", item.get("score"))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            text, score = item[0], item[1]
            if not isinstance(text, str):
                text, score = item[1], item[0]
        else:
            text, score = str(item), None
        if str(text).strip():
            chunks.append((str(text), float(score) if score is not None else None))
    return chunks


def load_policies():
    """Split the policy file into {UPPERCASE HEADING: body}."""
    if not POLICY_FILE.exists():
        return None
    sections, current = {}, None
    for line in POLICY_FILE.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        is_heading = (s and s.isupper() and 4 <= len(s) <= 80 and not s.endswith((".", ":", ",")))
        if is_heading:
            current = s
            sections.setdefault(current, [])
        elif current and s:
            sections[current].append(s)
    return {k: "\n\n".join(v) for k, v in sections.items()}


def set_question(q: str):
    st.session_state.question_input = q


def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"


def run_query(question: str):
    """Existing pipeline: cache -> retrieve -> generate -> save."""
    hit, cached, sim = parse_cache(check_cache(question))
    if hit and cached:
        st.session_state.hits += 1
        return dict(kind="hit", sim=sim, answer=cached)

    st.session_state.misses += 1
    chunks = parse_chunks(retrieve_information(question))
    chunks = [c for c in chunks if c[1] is None or c[1] >= RELEVANCE_THRESHOLD]
    if not chunks:
        return dict(kind="miss", sim=sim, chunks=[], answer=None, saved=False)
    answer = generate_answer(question, [c[0] for c in chunks])
    saved = False
    if answer:
        add_to_cache(question, answer)
        saved = True
    return dict(kind="miss", sim=sim, chunks=chunks, answer=answer, saved=saved)


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🧠 Campus Policy AI")
    st.markdown('<p class="muted">AI-Powered College Policy Assistant</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown("**Appearance**")
    st.markdown(f"Current theme: {st.session_state.theme.capitalize()}")
    st.button("☀️ Switch to Light Mode" if st.session_state.theme == "dark" else "🌙 Switch to Dark Mode",
              on_click=toggle_theme, use_container_width=True, key="theme_btn")
    st.divider()
    st.markdown("**Quick Questions**")
    for i, q in enumerate(QUICK_QUESTIONS):
        st.button(q, key=f"quick_{i}", on_click=set_question, args=(q,), use_container_width=True)

# ---------------------------------------------------------------- header
st.markdown(
    '''
    <div class="brand-title">🧠 Campus Policy AI</div>
    <div class="brand-sub">AI-Powered College Policy Assistant</div>
    <span class="badge">🟢 System Online</span>
    ''',
    unsafe_allow_html=True
)

# ---------------------------------------------------------------- status
st.markdown("### ⚙️ System Status")
online, model_ok = ollama_status()
c1, c2, c3 = st.columns(3)
with c1:
    card("LLM Service", "🟢 Ollama Online" if online else "🔴 Ollama Offline")
with c2:
    card("Language Model", "🟢 Qwen 1.5B Ready" if model_ok else "🔴 Qwen 1.5B Unavailable")
with c3:
    card("Retrieval System", "🟢 RAG Ready")
if not online:
    st.warning("Ollama is not running. Start it with `ollama serve`.")
elif not model_ok:
    st.warning(f"Model not found. Install it with `ollama pull {MODEL_NAME}`.")

# -------------------------------------------------------------- question
st.markdown("### 💬 Ask a Policy Question")
st.text_input("Policy question", key="question_input", label_visibility="collapsed",
              placeholder="Example: What is the minimum attendance requirement?")
ask = st.button("🔍 Ask Question", type="primary", use_container_width=True)

if ask:
    q = st.session_state.question_input.strip()
    if not q:
        st.warning("Enter a question first.")
    else:
        with st.spinner("Searching college policies..."):
            try:
                st.session_state.result = run_query(q)
            except Exception as exc:  # keep UI alive on backend errors
                st.session_state.result = None
                st.error(f"Something went wrong while answering: {exc}")

# ---------------------------------------------------------------- result
r = st.session_state.result
if r:
    if r["kind"] == "hit":
        st.markdown('<span class="pill pill-hit">⚡ CACHE HIT</span>', unsafe_allow_html=True)
        st.markdown("**Similarity**")
        st.markdown(f"`{r['sim']:.3f}`")
        st.markdown("**Answer retrieved from the semantic cache.**")
        st.markdown("#### 💬 Answer")
        st.markdown(f'<div class="answer">{esc(r["answer"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-miss">🔄 CACHE MISS</span>', unsafe_allow_html=True)
        st.markdown("**Best Cache Similarity**")
        st.markdown(f"`{r['sim']:.3f}`")
        st.markdown("#### 📚 Retrieved Information")
        if not r["chunks"]:
            st.info("No sufficiently relevant policy information was found.")
        else:
            for i, (text, score) in enumerate(r["chunks"], 1):
                label = f"Policy Section {i}" + (f" — Similarity: {score:.3f}" if score is not None else "")
                with st.expander(label):
                    st.markdown(text)
            st.markdown("#### 🤖 Generated Answer")
            st.markdown(f'<div class="answer">{esc(r["answer"])}</div>', unsafe_allow_html=True)
            if r["saved"]:
                st.success("💾 New answer added to semantic cache.")

# --------------------------------------------------------------- metrics
st.markdown("### 📊 Session Performance")
hits, misses = st.session_state.hits, st.session_state.misses
total = hits + misses
rate = (hits / total * 100) if total else 0.0
m1, m2, m3 = st.columns(3)
with m1:
    card("Cache Hits", str(hits), "metric-value")
with m2:
    card("Cache Misses", str(misses), "metric-value")
with m3:
    card("Cache Hit Rate", f"{rate:.1f}%", "metric-value")

# -------------------------------------------------------------- policies
st.markdown("### 📚 College Policies")
policies = load_policies()
if policies is None:
    st.error(f"Policy file not found at `{POLICY_FILE}`. Make sure data/college_policy.txt exists.")
elif not policies:
    st.info("No policy headings were detected in the policy file.")
else:
    for heading, body in policies.items():
        with st.expander(f"📄 {heading}"):
            st.markdown(body or "_No content under this heading._")