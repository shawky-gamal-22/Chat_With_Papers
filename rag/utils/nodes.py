from store.llm.factory import LLMFactory
from store import ChromaDB
from .state import RagState
from helpers.config import get_settings
import json


class Node:
    def __init__(self):

        self.llm_factory = LLMFactory()
        self.settings = get_settings()
        self.vector_db = ChromaDB()
        self.llm_client = self.llm_factory.create_llm("groq")

    def refine_user_question(self, state: RagState) -> str:
        """Refine the user's question. convert the user question into two different questions."""

        not_refined_question = state["question"]
        system_prompt = """You are a helpful assistant that refines user questions for better retrieval. 
                        Please split the user's question into two distinct questions that can be used for retrieval. 
                        Make sure to keep the original intent of the user's question intact. 
                        Return the in a JSON format with two keys: 'q1' and 'q2' ONLY."""

        user_prompt = f"Original question: {not_refined_question}\n\nRefined questions:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self.llm_client.invoke(messages)
        response_data = json.loads(response.content)
        q1 = response_data.get("q1", "")
        q2 = response_data.get("q2", "")
        state["q1"] = q1
        state["q2"] = q2
        return state

    def retrieve_documents(self, state: RagState) -> RagState:
        """Retrieve documents based on the refined questions."""
        q1 = state["q1"]
        q2 = state["q2"]

        docs1 = self.vector_db.similarity_search(
            collection_name="my_collection", query=q1, n_results=2
        )
        docs2 = self.vector_db.similarity_search(
            collection_name="my_collection", query=q2, n_results=2
        )
        state["docs1"] = docs1["documents"][0]
        state["docs2"] = docs2["documents"][0]
        return state

    def filter_with_rrf(self, state: RagState) -> RagState:
        """Filter the retrieved documents using Reciprocal Rank Fusion (RRF)."""
        docs1 = state["docs1"]
        docs2 = state["docs2"]

        # Simple RRF implementation: assign scores based on rank and combine
        def rrf_score(rank):
            return 1 / (rank + 1)

        doc_scores = {}
        for rank, doc in enumerate(docs1):
            doc_scores[doc] = doc_scores.get(doc, 0) + rrf_score(rank)
        for rank, doc in enumerate(docs2):
            doc_scores[doc] = doc_scores.get(doc, 0) + rrf_score(rank)

        # Sort documents by score and take top N
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        state["final_docs"] = [doc for doc, score in sorted_docs[:4]]
        return state

    def generate_answer(self, state: RagState) -> RagState:
        """Generate an answer based on the final retrieved documents."""
        final_docs = state["final_docs"]
        question = state["question"]

        system_prompt = """You are a helpful assistant that generates answers based on retrieved documents. 
                        Please use the following documents to answer the user's question. 
                        Make sure to provide a concise and accurate answer."""

        user_prompt = f"Question: {question}\n\nDocuments:\n{final_docs}\n\nAnswer:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self.llm_client.invoke(messages)
        state["answer"] = response.content
        return state


if __name__ == "__main__":
    node = Node()
    state = RagState(messages=[], question="What are the key features of Llama3?")
    refined_question = node.refine_user_question(state)
    retrieved_documents = node.retrieve_documents(state)
    print(retrieved_documents["docs1"])
    print(retrieved_documents["docs2"])
    filtered_docs = node.filter_with_rrf(state)
    print(filtered_docs["final_docs"])
