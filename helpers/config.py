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

    class Config:
        env_file = ".env"


def get_settings() -> Settings:
    return Settings()
