import os
from store import FaissIndex
from store import sentence_transformer_encoder
from helpers.config import get_settings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from typing import List
import pickle


class IndexPipeline:
    def __init__(self, path_to_markdown_file):

        self.settings = get_settings()
        self.path = self.settings.DEST_LLAMMA3_PATH
        self.headers = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.faiss = FaissIndex(self.settings.EMBEDDING_DIMENSIONS)
        self.encoder = sentence_transformer_encoder(self.settings)

    def reading_file(self, path: str):
        """Reads the markdown file and returns a list of documents."""
        file = self.path
        loader = TextLoader(file, encoding="utf-8")
        documents = loader.load()
        return documents

    def splitting(self, documents):
        """Splits the documents into smaller chunks using MarkdownHeaderTextSplitter."""
        text_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=self.headers)
        split_docs = text_splitter.split_text(documents[0].page_content)
        return split_docs

    def encoding(self, splitted_docs: List[str]):
        docs = [doc.page_content for doc in splitted_docs]
        meta_data = [doc.metadata for doc in splitted_docs]
        encoded_docs = self.encoder.encod(docs)

        return encoded_docs, meta_data

    def index(self, encoded_docs, ids):
        # ids = [str(i) for i, _ in enumerate(encoded_docs)]
        print(len(ids))
        print(len(encoded_docs))
        self.faiss.insert_embeddings(encoded_docs, ids)

    def save_index_files(self, files):
        output_dir = "./faiss-en-docs"
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, "data.pickle"), "wb") as handle:
            pickle.dump(files, handle, protocol=pickle.HIGHEST_PROTOCOL)

        with open(os.path.join(output_dir, "index.pickle"), "wb") as handle:
            pickle.dump(self.faiss, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def index_pipeline(self):

        documents = self.reading_file(self.path)
        print("Got docs")
        split_docs = self.splitting(documents=documents)
        print("splited them")
        encoded_docs, _ = self.encoding(split_docs)
        print("Yes encoded them")
        db = {}
        for i, doc in enumerate(split_docs):
            db[i] = doc
        ids = list(db.keys())

        self.index(encoded_docs=encoded_docs, ids=ids)
        print("YAAA Indexed them")

        self.save_index_files(db)
        print("YES SIR I saved them")


if __name__ == "__main__":
    index_pipe = IndexPipeline("dfga")
    index_pipe.index_pipeline()
