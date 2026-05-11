from .groq import GroqLLM


class LLMFactory:
    def __init__(self):
        pass

    def create_llm(self, name: str):
        if name == "groq":
            return GroqLLM().return_client()
        else:
            raise ValueError(f"Unknown LLM name: {name}")
