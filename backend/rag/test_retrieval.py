
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTORSTORE_PATH = PROJECT_ROOT / "backend" / "rag" / "vectorstore"

EMBEDDING_MODEL = "nomic-embed-text"


def test_retrieval():
    print("Loading embedding model...")

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    print("Loading FAISS database...")

    vectorstore = FAISS.load_local(
        str(VECTORSTORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    question = "What are the major video game genres and their characteristics?"

    print("\nSearching for relevant information...")

    results = vectorstore.similarity_search(
        question,
        k=3
    )

    for i, document in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", document.metadata.get("source"))
        print("Content:")
        print(document.page_content)


if __name__ == "__main__":
    test_retrieval()
