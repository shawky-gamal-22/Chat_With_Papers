from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator


class RagState(TypedDict):
    """State of the RAG application."""

    messages: Annotated[list[AnyMessage], operator.add]
    question: str = ""
    answer: str = ""
    q1: str = ""
    q2: str = ""
    docs1: list[str] = []
    docs2: list[str] = []
    final_docs: list[str] = []
