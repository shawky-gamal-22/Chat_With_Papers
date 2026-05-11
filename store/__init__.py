from .llm.factory import LLMFactory

__all__ = ["LLMFactory", "ChromaDB"]


def __getattr__(name: str):
    if name == "ChromaDB":
        from .vectordb.chromadb import ChromaDB

        return ChromaDB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
