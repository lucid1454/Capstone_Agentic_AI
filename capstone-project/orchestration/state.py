from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    messages: list[dict[str, str]]
    next: str
    user_query: str
    effective_query: str
    agent_context: str
    final_response: str
    execution_trace: list[dict[str, str]]
    pending_route: list[str]
    chat_history: list[dict[str, str]]
    known_customer_id: str
    last_topic: str
