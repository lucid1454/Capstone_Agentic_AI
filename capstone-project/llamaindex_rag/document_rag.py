from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "documents"
INDEX_DIR = ROOT / "data" / "vector_index"

load_dotenv(ROOT / ".env")

try:
    from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex, load_index_from_storage
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from langchain_openai import ChatOpenAI
    from llama_index.llms.langchain import LangChainLLM

    def _get_models():
        Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.llm = LangChainLLM(llm=ChatOpenAI(model="gpt-4o-mini", temperature=0))

    _get_models()
except Exception:
    Settings = None
    SimpleDirectoryReader = None
    StorageContext = None
    VectorStoreIndex = None
    load_index_from_storage = None


def _get_index():
    if VectorStoreIndex is None:
        return None
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if any(INDEX_DIR.iterdir()):
        storage_context = StorageContext.from_defaults(persist_dir=str(INDEX_DIR))
        return load_index_from_storage(storage_context)
    else:
        documents = SimpleDirectoryReader(str(DOCS_DIR)).load_data()
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=str(INDEX_DIR))
        return index


def _keyword_score(question: str, text: str) -> int:
    words = {w.strip(".,?!:;()").lower() for w in question.split() if len(w) > 2}
    haystack = text.lower()
    return sum(1 for word in words if word in haystack)


def search_policy_documents(query: str) -> str:
    """Answers a telecom policy question by searching the policy document library."""
    index = _get_index()
    if index is None:
        return "Policy documents are currently unavailable."

    try:
        query_engine = index.as_query_engine()
        response = query_engine.query(query)
        return str(response)
    except Exception as e:
        return f"Error searching policies: {e}"


def answer_policy_question(question: str) -> str:
    """LlamaIndex VectorStoreIndex policy QA over the provided TXT files."""
    return search_policy_documents(question)
