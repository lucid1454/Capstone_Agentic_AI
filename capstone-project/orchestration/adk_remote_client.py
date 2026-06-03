from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import requests
import asyncio
from typing import Any
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions.session import Session
from unittest.mock import AsyncMock
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "telecom_ops.db"
NETWORK_URL = "http://127.0.0.1:8001"
BILLING_URL = "http://127.0.0.1:8002"
_PROCS: dict[str, subprocess.Popen] = {}


NETWORK_REMOTE_AGENT = RemoteA2aAgent(
    name="NetworkDiagnosticsADK",
    agent_card=f"{NETWORK_URL}/.well-known/agent-card.json",
    description="Remote A2A wrapper for the Network Diagnostics ADK service.",
)
BILLING_REMOTE_AGENT = RemoteA2aAgent(
    name="BillingResolutionADK",
    agent_card=f"{BILLING_URL}/.well-known/agent-card.json",
    description="Remote A2A wrapper for the Billing Resolution ADK service.",
)


def service_running(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url}/.well-known/agent-card.json", timeout=0.5)
        return response.ok
    except requests.RequestException:
        return False


def _start_service(name: str, script: Path, port: int) -> None:
    if service_running(f"http://127.0.0.1:{port}"):
        return
    proc = subprocess.Popen(
        [sys.executable, str(script), "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0,
    )
    _PROCS[name] = proc
    deadline = time.time() + 6
    while time.time() < deadline:
        if service_running(f"http://127.0.0.1:{port}"):
            return
        time.sleep(0.25)


def ensure_adk_services() -> None:
    _start_service("network", ROOT / "adk-services" / "network_diagnostics" / "agent.py", 8001)
    _start_service("billing", ROOT / "adk-services" / "billing_resolution" / "agent.py", 8002)


def _get_dummy_ctx() -> InvocationContext:
    session = Session(id="remote_client_session", appName="adk_client", userId="user")
    session_service = AsyncMock()
    return InvocationContext(
        session_service=session_service,
        invocation_id="remote_invoke",
        session=session,
        branch="main"
    )


def _run_agent(agent: Any, query: str) -> str:
    async def _do():
        ctx = _get_dummy_ctx()
        out = []
        try:
            async for event in agent.run(node_input={"query": query}, ctx=ctx):
                if getattr(event, "content", None) and event.content.parts:
                    for p in event.content.parts:
                        if hasattr(p, "text") and p.text:
                            out.append(p.text)
                elif hasattr(event, "output") and event.output:
                    out.append(str(event.output))
        except Exception as e:
            return f"Agent invocation failed: {e}"
        return "".join(out)
    return asyncio.run(_do())


def run_network_diagnostics(query: str) -> str:
    ensure_adk_services()
    return _run_agent(NETWORK_REMOTE_AGENT, query)


def run_billing_resolution(query: str) -> str:
    ensure_adk_services()
    return _run_agent(BILLING_REMOTE_AGENT, query)


def reset_demo_billing_state() -> None:
    """Restore CUST-10002 to the seed state for repeated evaluator demos."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM billing_credits WHERE customer_id = 'CUST-10002'")
        conn.execute("UPDATE billing_accounts SET current_balance = 131.98 WHERE customer_id = 'CUST-10002'")
        conn.commit()
