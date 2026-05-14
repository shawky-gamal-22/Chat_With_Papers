from store.llm.factory import LLMFactory
from store import ChromaDB, sentence_transformer_encoder
from .state import RagState
from helpers.config import get_settings
import json
import pickle


class Node:
    def __init__(self):

        self.llm_factory = LLMFactory()
        self.settings = get_settings()
        self.encoder = sentence_transformer_encoder(self.settings)
        with open("./faiss-en-docs/index.pickle", "rb") as handle:
            self.vector_db = pickle.load(handle)

        with open("./faiss-en-docs/data.pickle", "rb") as handle:
            self.data = pickle.load(handle)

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

        e1 = self.encoder.encod([q1])
        e2 = self.encoder.encod([q2])

        results1 = self.vector_db.search(query_embedded=e1, k=3)
        results2 = self.vector_db.search(query_embedded=e2, k=3)

        ids1 = results1[1][0]
        ids2 = results2[1][0]

        docs1 = []
        docs2 = []
        for id in ids1:
            docs1.append(self.data[id].page_content)

        for id in ids2:
            docs2.append(self.data[id].page_content)

        state["docs1"] = docs1
        state["docs2"] = docs2
        print(self.vector_db)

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
    print(retrieved_documents)
    # print(retrieved_documents["docs1"])
    # print(retrieved_documents["docs2"])
    # filtered_docs = node.filter_with_rrf(state)
    # print(filtered_docs["final_docs"])
