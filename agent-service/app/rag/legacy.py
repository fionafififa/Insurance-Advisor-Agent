"""Runtime retrieval for the existing clause collection."""

from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings

from app.core.config import LEGACY_CLAUSE_COLLECTION, settings
from app.rag.retriever import ParentChunkRetriever


vector_store = Milvus(
    embedding_function=OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024),
    collection_name=LEGACY_CLAUSE_COLLECTION,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": settings.rag.milvus_url},
    auto_id=True,
)
retriever = ParentChunkRetriever(vector_store)


def close_rag() -> None:
    vector_store.client.close()
