"""Etape 3 : Chunking & Metadata (LangChain RecursiveCharacterTextSplitter)."""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: list, chunk_size: int = 512, chunk_overlap: int = 64):
    """Decoupe les pages en chunks et conserve les metadonnees obligatoires.

    Retourne (chunks, metadatas) avec : source, page, pillar, section, chunk_id.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks, metas = [], []
    for p in pages:
        for c in splitter.split_text(p["text"]):
            chunks.append(c)
            metas.append({
                "source": p["source"],
                "page": p["page"],
                "pillar": p["pillar"],
                "section": p["section"],
                "chunk_id": f"{p['source']}::p{p['page']}::{len(chunks)}",
            })
    return chunks, metas
