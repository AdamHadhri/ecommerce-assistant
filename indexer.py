
"""Indexation des règles de la boutique dans ChromaDB (à lancer une fois avant l'agent).

    uv run indexer.py
"""

import os

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

load_dotenv()

FICHIER_PDF = os.getenv("FICHIER_PDF", "politique_boutique.pdf")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION = os.getenv("COLLECTION", "politique_boutique")


class EmbeddingsChromaLocal(Embeddings):
    """Embeddings locaux via ONNX (all-MiniLM-L6-v2 intégré à ChromaDB, sans clé API)."""

    def __init__(self):
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in self._ef([text])[0]]


def load_pdf(file_path):
    """Load PDF pages as LangChain Documents using pypdf."""

    reader = PdfReader(file_path)
    docs = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "page": page_number
                    }
                )
            )

    return docs


def connecter_chroma():
    """Connect to ChromaDB with local ONNX embeddings (no API key needed)."""

    embeddings = EmbeddingsChromaLocal()

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


if __name__ == "__main__":

    # 1. LOAD PDF
    docs = load_pdf(FICHIER_PDF)
    print("Pages chargées :", len(docs))

    # 2. CHUNKING
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)
    print("Chunks :", len(chunks))

    # 3 + 4. LOCAL EMBEDDINGS + CHROMADB STORAGE
    db = connecter_chroma()

    # Clear existing collection
    db.reset_collection()

    # Add new chunks
    db.add_documents(chunks)

    print(
        f"Index ChromaDB créé : {len(chunks)} chunks "
        f"dans '{COLLECTION}' ({CHROMA_DIR})"
    )

    # 5. QUICK RETRIEVER TEST
    question = "Puis-je retourner un produit après 20 jours ?"

    print(f"\nTest : {question}")

    results = db.similarity_search(question, k=2)

    for doc in results:
        content = doc.page_content.replace("\n", " ")[:120]
        print("  •", content, "...")
