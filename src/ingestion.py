

from pathlib import Path
import re
import pymupdf


def clean_text(text):
    """Clean unnecessary whitespace from extracted text."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_documents(folder_path):
    """Extract text and metadata from all PDF documents."""

    documents = []
    folder = Path(folder_path)

    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    pdf_files = sorted(folder.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF documents.\n")

    for pdf_path in pdf_files:

        print(f"Processing: {pdf_path.name}")

        extracted_pages = 0

        try:
            with pymupdf.open(pdf_path) as pdf:

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text(sort=True)
                    text = clean_text(text)

                    if not text:
                        continue

                    document = {
                        "document_id": f"{pdf_path.stem}_page_{page_number}",
                        "source": pdf_path.name,
                        "page": page_number,
                        "text": text,
                        "word_count": len(text.split())
                    }

                    documents.append(document)
                    extracted_pages += 1

            print(f"  Extracted pages: {extracted_pages}")

        except Exception as error:
            print(f"  Error processing {pdf_path.name}: {error}")

    return documents



def save_documents(documents, output_path):
    """Save extracted documents to a JSON file."""

    import json

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nProcessed documents saved to: {output_path}")
