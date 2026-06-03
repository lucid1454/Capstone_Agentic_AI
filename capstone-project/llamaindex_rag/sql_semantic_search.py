"""
LlamaIndex Semantic SQL — ObjectIndex + SQLTableRetrieverQueryEngine.
 
Automatically selects the right table(s) for a natural-language analytics question
and generates + executes SQL against data/telecom_ops.db.
"""
 
import os
from dotenv import load_dotenv
 
from sqlalchemy import create_engine
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.objects import SQLTableNodeMapping, ObjectIndex, SQLTableSchema
from llama_index.core.query_engine import SQLTableRetrieverQueryEngine
from llama_index.core import SQLDatabase
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
 
# ── paths ───────────────────────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
 
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "telecom_ops.db")
 
# ── lazy settings initialization ────────────────────────────────────────────
_settings_initialized = False
 
 
def _init_settings():
    """Initialize LlamaIndex Settings only once per process."""
    global _settings_initialized
    if not _settings_initialized:
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
        _settings_initialized = True
 
# ── Semantic table context strings ──────────────────────────────────────────
TABLE_SCHEMAS = [
    SQLTableSchema(
        table_name="network_outages",
        context_str=(
            "Records of historical network outages for Prodapt telecom. "
            "Columns include outage_id, region, tower_id, start_time, end_time, "
            "severity (CRITICAL, HIGH, MEDIUM, LOW), affected_customers count, "
            "root_cause description, and incident_id. Use this table to answer "
            "questions about outage frequency, severity trends, affected customer counts, "
            "and root cause analysis by region."
        ),
    ),
    SQLTableSchema(
        table_name="network_towers",
        context_str=(
            "Inventory of Prodapt cell towers. Columns include tower_id, region, "
            "city, technology (LTE or 5G), status (OPERATIONAL, DEGRADED, OUTAGE, "
            "MAINTENANCE), capacity_subscribers, and last_maintenance date. Use this "
            "table to find tower locations, count towers by region or technology, "
            "check tower operational status, and identify maintenance schedules."
        ),
    ),
    SQLTableSchema(
        table_name="tower_performance",
        context_str=(
            "Performance metrics for Prodapt cell towers recorded over time. "
            "Columns include tower_id, avg_latency_ms, packet_loss_pct, "
            "throughput_mbps, signal_strength_dbm, and recorded_at timestamp. "
            "Use this table for questions about tower latency, packet loss, "
            "throughput, signal strength, and performance comparisons."
        ),
    ),
    SQLTableSchema(
        table_name="customer_subscriptions",
        context_str=(
            "Customer subscription plans at Prodapt telecom. Columns include "
            "customer_id, account_type (Consumer, Business, Enterprise), plan_name, "
            "data_limit_gb, monthly_fee, contract_end date, and region. Use this "
            "table for questions about customer plans, pricing, data limits, "
            "contract information, and subscriber counts by account type or region."
        ),
    ),
]
 
 
def _build_query_engine() -> SQLTableRetrieverQueryEngine:
    """Build the semantic SQL query engine with ObjectIndex table selection."""
    _init_settings()
    engine = create_engine(f"sqlite:///{DB_PATH}")
    sql_database = SQLDatabase(engine)
 
    # Map database tables to index nodes
    table_node_mapping = SQLTableNodeMapping(sql_database)
 
    # Build ObjectIndex for semantic table retrieval
    obj_index = ObjectIndex.from_objects(
        TABLE_SCHEMAS,
        table_node_mapping,
        VectorStoreIndex,
    )
 
    # Create retriever-based query engine
    query_engine = SQLTableRetrieverQueryEngine(
        sql_database,
        obj_index.as_retriever(similarity_top_k=2),
    )
    return query_engine
 
 
# Module-level lazy initialization
_query_engine: SQLTableRetrieverQueryEngine | None = None
 
 
def _get_engine() -> SQLTableRetrieverQueryEngine:
    global _query_engine
    if _query_engine is None:
        _query_engine = _build_query_engine()
    return _query_engine
 
 
def query_network_analytics(question: str) -> str:
    """
    Answer a network analytics question by auto-selecting tables and generating SQL.
    Returns a synthesized natural-language answer string.
    """
    engine = _get_engine()
    response = engine.query(question)
    return str(response)
 
 
# ── quick self-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    answer = query_network_analytics(
        "Which region had the most CRITICAL network outages?"
    )
    print("\n--- Semantic SQL Answer ---")
    print(answer)
