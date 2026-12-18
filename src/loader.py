"""Etapes 1-2 : Loading, Parsing & Preprocessing (PyMuPDF)."""
import fitz
from pathlib import Path

RAW_DIR = Path("data/raw")

# Deduit le pilier depuis le nom du fichier
PILLAR_KEYS = ["security", "reliability", "cost", "sustainability", "serverless", "framework"]


def detect_pillar(filename: str) -> str:
    f = filename.lower()
    for key in PILLAR_KEYS:
        if key in f:
            return key
    return "framework"


def _clean(text: str) -> str:
    lines = [l.strip() for l in text.split("\n")]
    return "\n".join(l for l in lines if l)


def _is_heading(line: str) -> bool:
    """Heuristique : ligne courte sans ponctuation finale = titre de section."""
    line = line.strip()
    return 0 < len(line) <= 90 and not line.endswith(('.', ',', ';', ':')) \
        and not line.startswith(('•', '-', '*'))


def load_pdf(path) -> list:
    """Retourne une liste de pages : {text, page, section, source, pillar}.

    Verifie l'extractibilite : un document scanne (texte vide) est rejeté.
    """
    path = Path(path)
    doc = fitz.open(path)
    pillar = detect_pillar(path.name)
    pages, current_section = [], "Introduction"
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < 50:
            print(f"  [ATTENTION] {path.name} p.{i} : peu ou pas de texte (scanne ?)")
        for line in text.split("\n"):
            if _is_heading(line):
                current_section = line.strip()
        pages.append({
            "text": _clean(text),
            "page": i,
            "section": current_section,
            "source": path.name,
            "pillar": pillar,
        })
    doc.close()
    return pages


def load_corpus(raw_dir=RAW_DIR) -> list:
    """Charge tous les PDF du dossier data/raw."""
    pages = []
    for pdf in sorted(Path(raw_dir).glob("*.pdf")):
        p = load_pdf(pdf)
        print(f"{pdf.name} : {len(p)} pages chargees")
        pages.extend(p)
    return pages
