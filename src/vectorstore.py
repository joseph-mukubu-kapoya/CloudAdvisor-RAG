"""Etape 5 : Indexing & Storage (ChromaDB persistant, distance cosinus)."""
import chromadb

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "cloudadvisor"


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def index_chunks(chunks: list, metadatas: list, embeddings, batch_size: int = 5000) -> int:
    """Indexe les chunks par lots compatibles avec la limite Chroma."""
    if len(chunks) != len(metadatas) or len(chunks) != len(embeddings):
        raise ValueError("chunks, metadatas et embeddings doivent avoir la meme taille")
    if batch_size < 1:
        raise ValueError("batch_size doit etre superieur a zero")

    collection = get_collection()
    embedding_rows = embeddings.tolist()
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=[m["chunk_id"] for m in metadatas[start:end]],
            documents=chunks[start:end],
            metadatas=metadatas[start:end],
            embeddings=embedding_rows[start:end],
        )
    return collection.count()


def collection_size() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0
