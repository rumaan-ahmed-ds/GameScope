from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"


def load_all_pdfs():
    all_documents = []

    pdf_files = sorted(DOCUMENTS_FOLDER.rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {DOCUMENTS_FOLDER}"
        )

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        for document in documents:
            document.metadata["source"] = pdf_path.name

        all_documents.extend(documents)

    return all_documents


if __name__ == "__main__":
    documents = load_all_pdfs()

    print("\n========== LOADING SUMMARY ==========")
    print(f"Total pages loaded: {len(documents)}")

    sources = sorted({
        document.metadata["source"]
        for document in documents
    })

    print(f"Total PDF sources: {len(sources)}")

    for source in sources:
        print(f"- {source}")

    print("\n========== SAMPLE EXTRACTED TEXT ==========")
    print(documents[0].page_content[:500])

    print("\n========== SAMPLE METADATA ==========")
    print(documents[0].metadata)
