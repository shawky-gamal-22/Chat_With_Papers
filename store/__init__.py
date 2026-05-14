from .llm.factory import LLMFactory
from .vectordb.providers.faiss import FaissIndex
from .vectordb.embedding_func import sentence_transformer_encoder

__all__ = ["LLMFactory", "ChromaDB"]


def __getattr__(name: str):
    if name == "ChromaDB":
        from .vectordb.providers.chromadb import ChromaDB

        return ChromaDB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
