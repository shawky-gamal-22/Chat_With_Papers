import chromadb
from ..embedding_func import get_sentence_transformer_ef
from helpers.config import get_settings


class ChromaDB:
    def __init__(self):
        """Initialize the ChromaDB instance.
        Args:
            collection_name (str): The name of the collection to use.
            persist_directory (str): The directory where the database will be persisted.

        Returns:
            None
        """
        self.settings = get_settings()
        self.chroma_client = chromadb.PersistentClient(
            path=self.settings.PERSIST_DIRECTORY
        )

    def get_or_create_collection_name(
        self, collection_name: str
    ) -> chromadb.api.models.Collection:
        """Get or create a collection by name.
        Args:
            collection_name (str): The name of the collection to get or create.
        Returns:
            The collection object.
        """
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name, embedding_function=get_sentence_transformer_ef()
        )

        if not self.collection:
            raise ValueError(
                f"Collection '{collection_name}' could not be created or accessed."
            )
        return self.collection

    def add_documents(
        self,
        collection_name: str,
        documents: list[str],
        ids: list[str] = None,
        metadatas: list[dict] = None,
    ) -> bool:
        """Add documents to a collection.
        Args:
            collection_name (str): The name of the collection to add documents to.
            documents (list[str]): The documents to add.
            ids (list[str]): The IDs for the documents.
            metadatas (list[dict]): The metadata for the documents.
        Returns:
            bool: True if the documents were added successfully, False otherwise.
        """
        collection = self.get_or_create_collection_name(collection_name)
        if not collection:
            raise False
        collection.add(documents=documents, ids=ids, metadatas=metadatas)
        return True

    def similarity_search(
        self, collection_name: str, query: str, n_results: int = 4
    ) -> list[str]:
        """Search for similar documents in a collection.
        Args:
            collection_name (str): The name of the collection to search in.
            query (str): The query to search for.
            k (int): The number of similar documents to return.
        Returns:
            list[str]: A list of similar documents.
        """
        collection = self.get_or_create_collection_name(collection_name)
        if not collection:
            raise ValueError(f"Collection '{collection_name}' could not be accessed.")
        return collection.query(query_texts=[query], n_results=n_results)
