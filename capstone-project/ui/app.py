from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import requests
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "telecom_ops.db"
VECTOR_DIR = ROOT / "data" / "vector_index"
NETWORK_URL = "http://127.0.0.1:8001"
BILLING_URL = "http://127.0.0.1:8002"


WORKER_COLORS = {
    "PolicyRAG": "#7c3aed",
    "NetworkAnalytics": "#2563eb",
    "NetworkDiagnosticsADK": "#0891b2",
    "BillingResolutionADK": "#059669",
    "CustomerCommsCrew": "#d97706",
    "SmallTalk": "#db2777",
    "ConversationMemory": "#4f46e5",
    "UnsupportedRequest": "#dc2626",
}

WORKER_EMOJIS = {
    "PolicyRAG": "📚",
    "NetworkAnalytics": "📊",
    "NetworkDiagnosticsADK": "📡",
    "BillingResolutionADK": "💳",
    "CustomerCommsCrew": "✉️",
    "SmallTalk": "👋",
    "ConversationMemory": "🧠",
    "UnsupportedRequest": "🚧",
}


def service_running(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url}/.well-known/agent-card.json", timeout=0.5)
        return response.ok
    except requests.RequestException:
        return False


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("known_customer_id", "")
    st.session_state.setdefault("last_topic", "")


def badge(label: str, ok: bool) -> str:
    cls = "ok" if ok else "bad"
    text = "Ready" if ok else "Stopped"
    icon = "●" if ok else "●"
    return f'<span class="status-badge {cls}"><span class="status-dot">{icon}</span>{escape(label)}: {text}</span>'


def render_trace(trace: list[dict[str, str]], expanded: bool = False) -> None:
    with st.expander("🧭 Agent Execution Trace", expanded=expanded):
        if not trace:
            st.info("No workers ran.")
            return

        chain = ["👤 User", "🧭 Supervisor"] + [
            f"{WORKER_EMOJIS.get(step.get('worker', ''), '•')} {step.get('worker', 'Unknown')}"
            for step in trace
        ] + ["✅ Finish"]
        st.markdown(
            '<div class="trace-chain">'
            + "".join(f'<span class="trace-pill">{escape(item)}</span>' for item in chain)
            + "</div>",
            unsafe_allow_html=True,
        )

        for index, step in enumerate(trace, start=1):
            worker = step.get("worker", "Unknown")
            color = WORKER_COLORS.get(worker, "#64748b")
            icon = WORKER_EMOJIS.get(worker, "•")
            output = str(step.get("output", ""))
            truncated = output[:500] + ("..." if len(output) > 500 else "")
            st.markdown(
                f"""
                <div class="trace-item" style="border-left-color: {color};">
                    <div class="trace-title"><span>{escape(icon)}</span> Step {index} - {escape(worker)}</div>
                    <div class="trace-output">{escape(truncated)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def handle_query(query_text: str) -> None:
    st.session_state.messages.append({"role": "user", "content": query_text})

    try:
        from orchestration.graph import run_telecom_assistant

        history = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in st.session_state.messages[:-1]
        ][-10:]

        with st.spinner("Running workflow..."):
            result = run_telecom_assistant(
                query_text,
                chat_history=history,
                known_customer_id=st.session_state.known_customer_id,
                last_topic=st.session_state.last_topic,
            )

        response = str(result.get("final_response", "No response generated."))
        trace = result.get("execution_trace", [])
        st.session_state.known_customer_id = str(result.get("known_customer_id", "") or st.session_state.known_customer_id)
        st.session_state.last_topic = str(result.get("last_topic", "") or st.session_state.last_topic)
        st.session_state.messages.append({"role": "assistant", "content": response, "trace": trace, "is_new": True})
    except Exception as exc:
        error = f"Workflow failed: {exc}"
        st.session_state.messages.append({"role": "assistant", "content": error, "trace": [], "is_new": True})

    st.rerun()


st.set_page_config(page_title="Prodapt AI Operations Center", layout="wide")
init_state()

st.markdown(
    """
    <style>
    :root {
        --app-accent: #2563eb;
        --app-accent-2: #14b8a6;
        --app-border: rgba(148, 163, 184, 0.28);
        --app-muted: #64748b;
        --app-soft: rgba(148, 163, 184, 0.12);
        --app-card: rgba(255, 255, 255, 0.72);
        --app-shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(20, 184, 166, 0.13), transparent 24rem),
            radial-gradient(circle at 88% 5%, rgba(37, 99, 235, 0.12), transparent 22rem),
            linear-gradient(180deg, rgba(37, 99, 235, 0.05), transparent 260px),
            var(--background-color);
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid var(--app-border);
    }

    .app-title {
        font-size: 2.15rem;
        font-weight: 750;
        letter-spacing: 0;
        margin-bottom: 0.15rem;
        color: var(--text-color);
    }

    .app-subtitle {
        color: var(--app-muted);
        font-size: 0.98rem;
        margin-bottom: 1.25rem;
    }

    .hero-panel {
        border: 1px solid var(--app-border);
        background: var(--app-card);
        box-shadow: var(--app-shadow);
        border-radius: 0.8rem;
        padding: 1rem 1.1rem;
        margin-bottom: 1.1rem;
    }

    .quick-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.75rem;
    }

    .quick-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        border: 1px solid var(--app-border);
        background: var(--app-soft);
        border-radius: 999px;
        padding: 0.3rem 0.65rem;
        font-size: 0.82rem;
        font-weight: 650;
        color: var(--text-color);
    }

    .status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.5rem 0 1rem;
    }

    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.55rem;
        border-radius: 0.45rem;
        border: 1px solid var(--app-border);
        font-size: 0.78rem;
        font-weight: 650;
        gap: 0.35rem;
    }

    .status-dot {
        font-size: 0.65rem;
        line-height: 1;
    }

    .status-badge.ok {
        color: #047857;
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(16, 185, 129, 0.28);
    }

    .status-badge.bad {
        color: #b91c1c;
        background: rgba(239, 68, 68, 0.11);
        border-color: rgba(239, 68, 68, 0.25);
    }

    .trace-chain {
        display: flex;
        gap: 0.4rem;
        flex-wrap: wrap;
        margin-bottom: 0.75rem;
    }

    .trace-pill {
        border: 1px solid var(--app-border);
        background: var(--app-soft);
        border-radius: 0.45rem;
        padding: 0.25rem 0.5rem;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .trace-item {
        border-left: 4px solid var(--app-accent);
        background: var(--app-card);
        border-top: 1px solid var(--app-border);
        border-right: 1px solid var(--app-border);
        border-bottom: 1px solid var(--app-border);
        border-radius: 0.55rem;
        padding: 0.8rem;
        margin: 0.65rem 0;
        box-shadow: 0 5px 16px rgba(15, 23, 42, 0.05);
    }

    .trace-title {
        font-weight: 700;
        margin-bottom: 0.35rem;
        display: flex;
        gap: 0.4rem;
        align-items: center;
    }

    .trace-output {
        color: var(--text-color);
        font-size: 0.9rem;
        line-height: 1.45;
        white-space: pre-wrap;
    }

    div[data-testid="stChatMessage"] {
        border-radius: 0.75rem;
    }

    .sidebar-note {
        border: 1px solid var(--app-border);
        background: var(--app-soft);
        border-radius: 0.65rem;
        padding: 0.75rem;
        color: var(--app-muted);
        font-size: 0.88rem;
        line-height: 1.45;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --app-border: rgba(148, 163, 184, 0.2);
            --app-muted: #94a3b8;
            --app-soft: rgba(30, 41, 59, 0.55);
            --app-card: rgba(15, 23, 42, 0.72);
            --app-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
        }

        .status-badge.ok {
            color: #6ee7b7;
        }

        .status-badge.bad {
            color: #fca5a5;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db_ready = DB_PATH.exists()
vector_ready = VECTOR_DIR.exists() and any(VECTOR_DIR.iterdir())
network_ok = service_running(NETWORK_URL)
billing_ok = service_running(BILLING_URL)

with st.sidebar:
    st.subheader("⚙️ System")
    st.markdown(
        '<div class="status-row">'
        + badge("Database", db_ready)
        + badge("Vector", vector_ready)
        + badge("Network ADK", network_ok)
        + badge("Billing ADK", billing_ok)
        + "</div>",
        unsafe_allow_html=True,
    )

    if not network_ok or not billing_ok:
        st.warning("Start both ADK services before demoing network or billing flows.")
        st.code(
            "python adk-services/network_diagnostics/agent.py --port 8001\n"
            "python adk-services/billing_resolution/agent.py --port 8002",
            language="powershell",
        )

    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.known_customer_id = ""
        st.session_state.last_topic = ""
        st.rerun()

    st.divider()
    st.subheader("🧩 Frameworks")
    st.markdown(
        """
        <div class="sidebar-note">
            <strong>LangGraph</strong> routes each message.<br>
            <strong>LlamaIndex</strong> handles policy docs and SQL.<br>
            <strong>Google ADK</strong> runs billing and network services.<br>
            <strong>CrewAI</strong> formats customer-ready replies.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero-panel">
        <div class="app-title">📡 Prodapt AI Operations Center</div>
        <div class="app-subtitle">A focused telecom support assistant for billing, outages, roaming, SLA credits, diagnostics, and upgrades.</div>
        <div class="quick-strip">
            <span class="quick-chip">💳 Billing</span>
            <span class="quick-chip">📡 Network</span>
            <span class="quick-chip">🌍 Roaming</span>
            <span class="quick-chip">📜 SLA</span>
            <span class="quick-chip">🧠 Memory</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            is_new = bool(message.get("is_new", False))
            render_trace(message.get("trace", []), expanded=is_new)
            message["is_new"] = False

prompt = st.chat_input("Type a message")
if prompt:
    handle_query(prompt)
