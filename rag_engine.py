"""
RAG Module
──────────
Uses Cohere embeddings + ChromaDB directly — NO LangChain.
Flow:
  1. Split report text into chunks
  2. Embed chunks with Cohere embed-english-v3.0
  3. Store in ChromaDB (in-memory per request)
  4. Query top-k chunks relevant to medical analysis
"""

import os
import uuid
import cohere
import chromadb
from dotenv import load_dotenv

load_dotenv()

# ── Cohere client ─────────────────────────────────────────────────────────────
co = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))


# ── Text Splitter (pure Python, no LangChain) ─────────────────────────────────
def split_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ── Embed with Cohere ─────────────────────────────────────────────────────────
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return list of embedding vectors via Cohere."""
    response = co.embed(
        texts=texts,
        model="embed-english-v3.0",
        input_type="search_document"
    )
    return response.embeddings


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    response = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query"
    )
    return response.embeddings[0]


# ── ChromaDB Vector Store ─────────────────────────────────────────────────────
def build_vectorstore(report_text: str) -> chromadb.Collection:
    """
    Chunk the report, embed each chunk, and store in a
    fresh in-memory ChromaDB collection.
    Returns the collection for querying.
    """
    client = chromadb.Client()                          # in-memory, no disk needed
    collection_name = f"report_{uuid.uuid4().hex[:8]}"
    collection = client.create_collection(collection_name)

    chunks = split_text(report_text)
    if not chunks:
        return collection

    embeddings = embed_texts(chunks)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    return collection


# ── Retrieve Relevant Context ─────────────────────────────────────────────────
def retrieve_context(report_text: str, query: str, top_k: int = 4) -> str:
    """
    Build vectorstore from report, embed the query,
    and return the top-k most relevant chunks as a string.
    """
    try:
        collection = build_vectorstore(report_text)
        query_embedding = embed_query(query)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count())
        )

        chunks = results.get("documents", [[]])[0]
        if not chunks:
            return report_text[:800]          # fallback: first 800 chars

        return "\n\n---\n\n".join(chunks)

    except Exception as e:
        print(f"[RAG] Error: {e}  — falling back to raw text")
        return report_text[:800]
