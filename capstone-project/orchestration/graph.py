from __future__ import annotations

import re

from orchestration.state import AgentState

from langgraph.graph import END, START, StateGraph


WORKER_NAMES = {
    "policy": "PolicyRAG",
    "analytics": "NetworkAnalytics",
    "diagnostics": "NetworkDiagnosticsADK",
    "billing": "BillingResolutionADK",
    "comms": "CustomerCommsCrew",
    "smalltalk": "SmallTalk",
    "memory": "ConversationMemory",
    "unsupported": "UnsupportedRequest",
}


def _append(state: AgentState, worker: str, output: str) -> None:
    state.setdefault("execution_trace", []).append({"worker": worker, "output": output})
    if worker not in {WORKER_NAMES["comms"], WORKER_NAMES["smalltalk"], WORKER_NAMES["memory"], WORKER_NAMES["unsupported"]}:
        previous = state.get("agent_context", "")
        state["agent_context"] = f"{previous}\n\n[{worker}]\n{output}".strip()


def extract_customer_id(text: str) -> str | None:
    match = re.search(r"\bCUST-\d{5}\b", text.upper())
    return match.group(0) if match else None


def _is_smalltalk(q: str) -> bool:
    stripped = q.strip().lower().strip(".!?")
    exact = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you doing",
        "thanks",
        "thank you",
        "who are you",
    }
    return stripped in exact or stripped.startswith(("hi ", "hello ", "hey "))


def _is_unsupported(q: str) -> bool:
    telecom_terms = [
        "billing", "charged", "charge", "credit", "dispute", "cust-", "balance",
        "outage", "latency", "packet loss", "tower", "signal", "5g", "lte",
        "roaming", "sla", "faq", "upgrade", "plan", "data", "network",
    ]
    unsupported_terms = [
        "recipe", "cook", "movie", "sports", "weather", "stock", "crypto",
        "homework", "essay", "politics", "joke", "poem", "song", "game",
    ]
    return any(term in q for term in unsupported_terms) and not any(term in q for term in telecom_terms)


def _is_memory_question(q: str) -> bool:
    memory_patterns = [
        "previous question",
        "last question",
        "what did i ask",
        "what was my question",
        "what is my customer id",
        "what customer id",
        "which customer",
        "my customer",
        "what were we talking",
        "what are we talking",
        "last topic",
        "remember",
        "conversation",
    ]
    return any(pattern in q for pattern in memory_patterns)


def _route(query: str) -> list[str]:
    q = query.lower()
    if _is_smalltalk(q):
        return ["smalltalk"]
    if _is_memory_question(q):
        return ["memory"]
    if _is_unsupported(q):
        return ["unsupported"]

    route: list[str] = []
    billing = any(term in q for term in ["billing", "charged", "charge", "dispute", "cust-", "balance"])
    if "credit" in q and not any(term in q for term in ["outage", "sla", "eligible", "policy"]):
        billing = True
    diagnostics = any(term in q for term in ["diagnose", "drops", "dropping", "tower", "not working", "signal"])
    analytics = any(term in q for term in ["outage", "latency", "packet loss", "how many", "which region", "most", "trend"])
    policy = any(term in q for term in ["policy", "roaming", "sla", "faq", "upgrade", "eligible", "rules"])

    if billing:
        route.append("billing")
    if diagnostics:
        route.append("diagnostics")
    if analytics:
        route.append("analytics")
    if policy:
        route.append("policy")
    if not route:
        route.append("unsupported")
    return route


def _effective_query(state: AgentState) -> str:
    query = state["user_query"]
    customer_id = extract_customer_id(query) or state.get("known_customer_id")
    route = _route(query)
    if customer_id and "billing" in route and not extract_customer_id(query):
        return f"{query} Customer ID: {customer_id}"
    return query


def supervisor(state: AgentState) -> AgentState:
    route = state.get("pending_route")
    if route is None:
        state = {**state, "effective_query": _effective_query(state)}
        route = _route(state["effective_query"])
        if route not in (["smalltalk"], ["unsupported"]):
            route = route + ["comms"]
    next_worker = route[0] if route else "FINISH"
    return {**state, "next": next_worker, "pending_route": route[1:]}


def policy_rag(state: AgentState) -> AgentState:
    from llamaindex_rag.document_rag import answer_policy_question

    new_state = {**state}
    _append(new_state, WORKER_NAMES["policy"], answer_policy_question(state.get("effective_query", state["user_query"])))
    return new_state


def network_analytics(state: AgentState) -> AgentState:
    from llamaindex_rag.sql_semantic_search import answer_network_analytics

    new_state = {**state}
    _append(new_state, WORKER_NAMES["analytics"], answer_network_analytics(state.get("effective_query", state["user_query"])))
    return new_state


def network_diagnostics_adk(state: AgentState) -> AgentState:
    from orchestration.adk_remote_client import run_network_diagnostics

    new_state = {**state}
    _append(new_state, WORKER_NAMES["diagnostics"], run_network_diagnostics(state.get("effective_query", state["user_query"])))
    return new_state


def billing_resolution_adk(state: AgentState) -> AgentState:
    from orchestration.adk_remote_client import run_billing_resolution

    new_state = {**state}
    _append(new_state, WORKER_NAMES["billing"], run_billing_resolution(state.get("effective_query", state["user_query"])))
    return new_state


def smalltalk_node(state: AgentState) -> AgentState:
    new_state = {**state}
    response = (
        "Hi. I am ready to help with Prodapt telecom support topics like billing disputes, "
        "network outages, roaming, SLA credits, 5G diagnostics, and device upgrades. "
        "Tell me what customer or service issue you want to work on."
    )
    new_state["final_response"] = response
    _append(new_state, WORKER_NAMES["smalltalk"], response)
    return new_state


def unsupported_node(state: AgentState) -> AgentState:
    new_state = {**state}
    response = (
        "Sorry, I am built for Prodapt telecom operations support. I can help with billing, "
        "credits, network outages, tower diagnostics, roaming policies, SLA eligibility, "
        "5G FAQs, and device upgrades, but I should not answer unrelated questions."
    )
    new_state["final_response"] = response
    _append(new_state, WORKER_NAMES["unsupported"], response)
    return new_state


def conversation_memory_node(state: AgentState) -> AgentState:
    new_state = {**state}
    q = state["user_query"].lower()
    history = state.get("chat_history", [])
    previous_user_messages = [
        msg["content"]
        for msg in history
        if msg.get("role") == "user" and msg.get("content") != state["user_query"]
    ]
    previous_question = previous_user_messages[-1] if previous_user_messages else ""
    customer_id = state.get("known_customer_id", "")
    last_topic = state.get("last_topic", "")

    if "customer id" in q or "which customer" in q or "my customer" in q:
        response = (
            f"The customer ID I currently remember is {customer_id}."
            if customer_id
            else "I do not have a customer ID in this conversation yet. Please include one like CUST-10002."
        )
    elif "previous question" in q or "last question" in q or "what did i ask" in q or "what was my question" in q:
        response = (
            f"Your previous question was: {previous_question}"
            if previous_question
            else "I do not have a previous user question in this chat yet."
        )
    elif "topic" in q or "what were we talking" in q or "what are we talking" in q:
        response = (
            f"We were last working on {last_topic}."
            if last_topic
            else "I do not have a saved topic yet. Ask me about billing, outages, roaming, SLA, diagnostics, or upgrades."
        )
    else:
        bits = []
        if previous_question:
            bits.append(f"Previous question: {previous_question}")
        if customer_id:
            bits.append(f"Customer ID: {customer_id}")
        if last_topic:
            bits.append(f"Last topic: {last_topic}")
        response = "Here is what I remember: " + "; ".join(bits) if bits else "I do not have conversation memory to report yet."

    new_state["final_response"] = response
    _append(new_state, WORKER_NAMES["memory"], response)
    return new_state


def customer_comms_crew(state: AgentState) -> AgentState:
    from orchestration.crew_nodes import create_customer_response

    new_state = {**state}
    final = create_customer_response(state["user_query"], state.get("agent_context", ""))
    new_state["final_response"] = final
    _append(new_state, WORKER_NAMES["comms"], final)
    return new_state


def _route_edge(state: AgentState) -> str:
    return state.get("next", "FINISH")


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("policy", policy_rag)
    graph.add_node("analytics", network_analytics)
    graph.add_node("diagnostics", network_diagnostics_adk)
    graph.add_node("billing", billing_resolution_adk)
    graph.add_node("comms", customer_comms_crew)
    graph.add_node("smalltalk", smalltalk_node)
    graph.add_node("memory", conversation_memory_node)
    graph.add_node("unsupported", unsupported_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        _route_edge,
        {
            "policy": "policy",
            "analytics": "analytics",
            "diagnostics": "diagnostics",
            "billing": "billing",
            "comms": "comms",
            "smalltalk": "smalltalk",
            "memory": "memory",
            "unsupported": "unsupported",
            "FINISH": END,
        },
    )
    for node in ("policy", "analytics", "diagnostics", "billing", "comms"):
        graph.add_edge(node, "supervisor")
    graph.add_edge("smalltalk", END)
    graph.add_edge("memory", END)
    graph.add_edge("unsupported", END)
    return graph.compile()


TELECOM_GRAPH = build_graph()


def run_telecom_assistant(
    user_query: str,
    chat_history: list[dict[str, str]] | None = None,
    known_customer_id: str | None = None,
    last_topic: str | None = None,
) -> dict[str, object]:
    customer_id = extract_customer_id(user_query) or known_customer_id
    initial_state: AgentState = {
        "messages": [{"role": "user", "content": user_query}],
        "next": "supervisor",
        "user_query": user_query,
        "agent_context": "",
        "execution_trace": [],
        "chat_history": chat_history or [],
        "known_customer_id": customer_id or "",
        "last_topic": last_topic or "",
    }
    state = TELECOM_GRAPH.invoke(initial_state)
    state["next"] = "FINISH"
    route_workers = [step["worker"] for step in state.get("execution_trace", [])]
    if "BillingResolutionADK" in route_workers:
        last_topic = "billing"
    elif "NetworkDiagnosticsADK" in route_workers or "NetworkAnalytics" in route_workers:
        last_topic = "network"
    elif "PolicyRAG" in route_workers:
        last_topic = "policy"

    return {
        "final_response": state.get("final_response", ""),
        "execution_trace": state.get("execution_trace", []),
        "agent_context": state.get("agent_context", ""),
        "known_customer_id": customer_id or "",
        "last_topic": last_topic or "",
    }
