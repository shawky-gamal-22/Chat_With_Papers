from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from helpers.config import get_settings
from sentence_transformers import SentenceTransformer
from typing import Union, List


def get_sentence_transformer_ef() -> SentenceTransformerEmbeddingFunction:
    settings = get_settings()
    return SentenceTransformerEmbeddingFunction(
        model_name=settings.EMBEDDING_MODEL_NAME,
        device="cpu",
        normalize_embeddings=False,
    )


class sentence_transformer_encoder:
    def __init__(self, config):
        self.settings = config

        self.embedder = SentenceTransformer(
            self.settings.EMBEDDING_MODEL_NAME,
            cache_folder=self.settings.CACHE_FOLDER_FOR_EMBEDDER,
        )

    def encod(self, texts: Union[str, List[str]]):
        return self.embedder.encode(texts, show_progress_bar=True)
