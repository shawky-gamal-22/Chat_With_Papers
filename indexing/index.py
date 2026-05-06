import sys

sys.path.insert(0, ".")

from store import ChromaDB
from helpers.config import get_settings
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.document_loaders import TextLoader

settings = get_settings()
chromadb = ChromaDB()

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]


def reading_file():
    """Reads the markdown file and returns a list of documents."""
    file = settings.DEST_LLAMMA3_PATH
    loader = TextLoader(file, encoding="utf-8")
    documents = loader.load()
    return documents


def split_documents(documents):
    """Splits the documents into smaller chunks using MarkdownHeaderTextSplitter."""
    text_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    split_docs = text_splitter.split_text(documents[0].page_content)
    return split_docs


def adding_to_chromadb(documents):
    """Adds the documents to ChromaDB."""

    ids = [f"doc_{i}" for i in range(len(documents))]
    for i, doc in enumerate(documents):
        chromadb.add_documents(
            collection_name="my_collection",
            documents=[doc.page_content],
            ids=ids[i : i + 1],
            metadatas=[doc.metadata],
        )

    return True


if __name__ == "__main__":
    print("Query about a question about Llama3...")
    question = "What are the key features of Llama3?"

    documents = chromadb.similarity_search(
        collection_name="my_collection", query=question, n_results=3
    )

    print("Retrieved documents:")
    print(documents)
