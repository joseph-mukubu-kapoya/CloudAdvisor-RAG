"""Etape 4 : Embeddings (sentence-transformers, modele multilingue e5).

IMPORTANT (specifique au modele e5) : prefixe "passage: " a l'indexation,
"query: " au retrieval. Embeddings normalises -> similarite cosinus directe.
"""
from functools import lru_cache
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_passages(chunks: list):
    model = get_embedding_model()
    return model.encode(
        ["passage: " + c for c in chunks],
        normalize_embeddings=True, show_progress_bar=True,
    )


def embed_query(question: str) -> "list[float]":
    model = get_embedding_model()
    return model.encode(
        ["query: " + question], normalize_embeddings=True
    )[0]
