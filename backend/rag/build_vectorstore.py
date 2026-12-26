from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from loaders.load_documents import load_all_pdfs
from loaders.split_documents import split_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTORSTORE_PATH = PROJECT_ROOT / "backend" / "rag" / "vectorstore"

EMBEDDING_MODEL = "nomic-embed-text"


def build_vectorstore():
    print("Loading PDFs...")
    documents = load_all_pdfs()

    print("\nSplitting documents...")
    chunks = split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("\nConnecting to Ollama...")
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    print("\nCreating FAISS vector database...")
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_PATH.mkdir(parents=True, exist_ok=True)

    print("\nSaving FAISS database...")
    vectorstore.save_local(str(VECTORSTORE_PATH))

    print("\nKnowledge base created successfully!")
    print(f"Saved at: {VECTORSTORE_PATH}")


if __name__ == "__main__":
    build_vectorstore()
