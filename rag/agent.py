from langgraph.graph import StateGraph, END, START
from .utils.nodes import Node
from .utils.state import RagState
import langsmith as ls
from dotenv import load_dotenv

load_dotenv(override=True)


class RagAgent:
    def __init__(self):
        self.node = Node()
        self.graph = StateGraph(RagState)

        self.graph.add_node("refine_questions", self.node.refine_user_question)
        self.graph.add_node("retrieve_documents", self.node.retrieve_documents)
        self.graph.add_node("filter_with_rrf", self.node.filter_with_rrf)
        self.graph.add_node("generate_answer", self.node.generate_answer)

        self.graph.add_edge(START, "refine_questions")
        self.graph.add_edge("refine_questions", "retrieve_documents")
        self.graph.add_edge("retrieve_documents", "filter_with_rrf")
        self.graph.add_edge("filter_with_rrf", "generate_answer")
        self.graph.add_edge("generate_answer", END)

        self.agent = self.graph.compile()


if __name__ == "__main__":
    agentt = RagAgent()
    initial_state = RagState(
        messages=[], question="What are the key features of Llama3?"
    )
    with ls.tracing_context(enabled=True):
        final_state = agentt.agent.invoke(
            {
                "messages": [],
                "question": "What is the vocabulary size of the tiktoken-based tokenizer used in Llama 3?",
            },
            config={"configurable": {"thread_id": 42}},
        )
    print("Final Answer:", final_state["answer"])
