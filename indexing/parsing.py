from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from helpers.config import get_settings
import os

settings = get_settings()
os.environ["HF_HOME"] = settings.HF_HOME

pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False
pipeline_options.do_table_structure = True

converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)

source = settings.SOURCE_LLAMMA3_PATH
output_file = settings.DEST_LLAMMA3_PATH


total_pages = 92
step = 5

print(f"Start processing the PDF and converting it to {output_file}...")

if os.path.exists(output_file):
    os.remove(output_file)

for start in range(1, total_pages + 1, step):
    end = min(start + step - 1, total_pages)
    page_range = (start, end)

    print(f"Start processing pages from : {page_range}...")

    try:
        result = converter.convert(source, page_range=page_range)
        markdown_content = result.document.export_to_markdown()

        with open(output_file, "a", encoding="utf-8") as f:
            f.write(markdown_content)
            f.write("\n\n")

    except Exception as e:
        print(f"Failed to process pages {page_range}: {e}")

print("✅ Successfully completed! You now have a complete Markdown file.")
