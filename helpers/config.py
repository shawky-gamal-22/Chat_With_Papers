from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    SOURCE_LLAMMA3_PATH: str
    DEST_LLAMMA3_PATH: str

    # Ebedding configs
    EMBEDDING_MODEL_NAME: str

    # ChromaDB configs
    PERSIST_DIRECTORY: str

    # HuggingFace configs
    HF_HOME: str
    CACHE_FOLDER_FOR_EMBEDDER: str
    EMBEDDING_DIMENSIONS: int

    # groq configs
    GROQ_API_KEY: str

    LANGCHAIN_TRACING_V2: bool
    LANGCHAIN_ENDPOINT: str
    LANGCHAIN_API_KEY: str
    LANGCHAIN_PROJECT: str

    class Config:
        env_file = ".env"


def get_settings() -> Settings:
    return Settings()
