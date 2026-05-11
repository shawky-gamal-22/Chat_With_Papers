from langchain_groq import ChatGroq
from helpers.config import get_settings


class GroqLLM:
    def __init__(self):
        self.settings = get_settings()
        self.client = ChatGroq(
            model="openai/gpt-oss-20b",
            api_key=self.settings.GROQ_API_KEY,
            temperature=0.5,
            max_retries=2,
        )

    def return_client(self):
        return self.client
