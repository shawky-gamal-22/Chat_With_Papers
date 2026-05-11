from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from helpers.config import get_settings


def get_sentence_transformer_ef() -> SentenceTransformerEmbeddingFunction:
    settings = get_settings()
    return SentenceTransformerEmbeddingFunction(
        model_name=settings.EMBEDDING_MODEL_NAME,
        device="cpu",
        normalize_embeddings=False,
    )
