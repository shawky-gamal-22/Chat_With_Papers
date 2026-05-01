from docling.document_converter import DocumentConverter
import os

os.environ["HF_HOME"] = "D:/huggingface_cache"

source = "D:\\ITI\\projects\\RAG\\data\\Llama3.pdf"

converter = DocumentConverter()

result = converter.convert(source)


print(result.document.export_to_markdown()[:500])
