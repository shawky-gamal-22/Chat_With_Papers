from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from helpers.config import get_settings

settings = get_settings()

sentence_transformer_ef = SentenceTransformerEmbeddingFunction(
    model_name=settings.EMBEDDING_MODEL_NAME, device="cpu", normalize_embeddings=False
)
