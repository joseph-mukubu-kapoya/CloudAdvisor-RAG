"""Construction de l'index : python ingest.py  (a lancer APRES avoir place les PDF dans data/raw/)."""
from src.loader import load_corpus
from src.chunker import chunk_pages
from src.embeddings import embed_passages
from src.vectorstore import index_chunks


def main():
    pages = load_corpus()
    if not pages:
        print("Aucun PDF trouve dans data/raw/ — voir data/LIENS_CORPUS.md pour telecharger le corpus.")
        return
    chunks, metas = chunk_pages(pages)
    print(f"{len(chunks)} chunks generes")
    embeddings = embed_passages(chunks)
    n = index_chunks(chunks, metas, embeddings)
    print(f"Index Chroma construit : {n} chunks")


if __name__ == "__main__":
    main()
