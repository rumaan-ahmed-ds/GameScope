import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def is_reference_only(text):
    cleaned_text = text.strip()

    if not cleaned_text:
        return True

    words = cleaned_text.split()

    url_count = len(
        re.findall(r"https?://|www\.", cleaned_text, re.IGNORECASE)
    )

    # Remove chunks dominated by URLs.
    if url_count >= 2 and len(words) < 120:
        return True

    # Remove short chunks that are mostly URLs.
    if url_count >= 1 and len(words) < 25:
        return True

    return False


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    useful_chunks = [
        chunk for chunk in chunks
        if not is_reference_only(chunk.page_content)
    ]

    removed_count = len(chunks) - len(useful_chunks)

    print(f"Original chunks: {len(chunks)}")
    print(f"Reference-only chunks removed: {removed_count}")
    print(f"Useful chunks retained: {len(useful_chunks)}")

    return useful_chunks


if __name__ == "__main__":
    from loaders.load_documents import load_all_pdfs

    documents = load_all_pdfs()
    chunks = split_documents(documents)

    print("\n========== CHUNKING SUMMARY ==========")
    print(f"Useful chunks retained: {len(chunks)}")

    print("\n========== FIRST CHUNK ==========")
    print(chunks[0].page_content)

    print("\n========== FIRST CHUNK METADATA ==========")
    print(chunks[0].metadata)