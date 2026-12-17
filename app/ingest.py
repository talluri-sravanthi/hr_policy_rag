"""Ingestion: load HR policy PDFs, split into overlapping chunks, embed, save a FAISS index."""
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .llm import embeddings

log = logging.getLogger(__name__)

CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 120       # keeps sentences that cross a boundary in both chunks


def load_documents(folder: str) -> list:
    docs = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        docs.extend(PyPDFLoader(str(pdf)).load())          # one Document per page, metadata has source + page
    if not docs:
        raise FileNotFoundError(f"No PDF files found in {folder}")
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ". ", " "])
    return splitter.split_documents(docs)


def build_index() -> int:
    chunks = split_documents(load_documents(settings.docs_dir))
    store = FAISS.from_documents(chunks, embeddings())
    store.save_local(settings.vector_dir)
    log.info("indexed %d chunks into %s", len(chunks), settings.vector_dir)
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"Indexed {build_index()} chunks")
