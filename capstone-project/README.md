# Prodapt Capstone - AI Operations Center

This project implements the capstone specification in `capstone-project-specification.html`.

## What is included

- Streamlit UI: `ui/app.py`
- LangGraph compiled supervisor graph: `orchestration/graph.py`
- LlamaIndex VectorStoreIndex policy RAG worker: `llamaindex_rag/document_rag.py`
- LlamaIndex ObjectIndex semantic SQL analytics worker: `llamaindex_rag/sql_semantic_search.py`
- Google ADK network diagnostics agent with A2A wrapping: `adk-services/network_diagnostics/agent.py`
- Google ADK billing resolution agent with A2A wrapping: `adk-services/billing_resolution/agent.py`
- CrewAI sequential final communication crew: `orchestration/crew_nodes.py`
- SQLite database: `data/telecom_ops.db`

## Run

```powershell
cd C:\Users\Admin\Documents\capstone-project
python -m streamlit run ui/app.py
```

The Streamlit app auto-starts the local ADK services when a query needs them.

Manual service commands:

```powershell
python adk-services/network_diagnostics/agent.py --port 8001
python adk-services/billing_resolution/agent.py --port 8002
```

## Demo Queries

- `What is Prodapt's roaming policy for Western Europe?`
- `Which region had the most CRITICAL network outages recently?`
- `My 5G keeps dropping in Austin near tower TX-512. Please diagnose.`
- `Customer CUST-10002 was charged twice for Unlimited Plus. Investigate and apply credit.`
- `We had a 6-hour outage in the Midwest. Am I eligible for an SLA credit and what does policy say?`

## Expected Trace

Each response includes an Agent Execution Trace with these worker names:

- `PolicyRAG`
- `NetworkAnalytics`
- `NetworkDiagnosticsADK`
- `BillingResolutionADK`
- `CustomerCommsCrew`
