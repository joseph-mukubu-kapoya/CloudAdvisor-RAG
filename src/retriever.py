"""Etape 6 : Retrieval — vectorise la question, retourne les Top-k chunks."""
from .embeddings import embed_query

TAU = 0.35  # seuil de similarite minimum -> insuffisance d'information (a calibrer)


def retrieve(collection, question: str, top_k: int = 5, tau: float = TAU) -> dict:
    q_emb = embed_query(question).tolist()
    res = collection.query(
        query_embeddings=[q_emb], n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks, max_score = [], 0.0
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        score = 1.0 - dist  # distance cosinus -> similarite
        max_score = max(max_score, score)
        chunks.append({"text": doc, "score": round(score, 3), **meta})
    return {
        "chunks": chunks,
        "max_score": round(max_score, 3),
        "insufficient": max_score < tau,
    }
