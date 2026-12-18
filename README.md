# ☁️ CloudAdvisor — Assistant documentaire RAG (AWS Well-Architected Framework)

Application de question-réponse fondée sur le **Retrieval-Augmented Generation (RAG)**, construite
avec le corpus public du [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html).
Mini-projet — Prompt Engineering & Agentic IA.

## Fonctionnalités
- Chat avec réponse contextualisée + sources (document, pages)
- Mode diagnostic : affichage des chunks récupérés et de leurs scores
- Détection d'insuffisance d'information (seuil de similarité réglable)
- Historique des échanges conservé pendant la session

## Pipeline RAG
Loading (PyMuPDF) → Parsing/Preprocessing → Chunking & métadonnées (LangChain, 512/64) →
Embeddings (multilingual-e5-base, préfixes e5 `passage:`/`query:`) → Indexation (ChromaDB, cosinus) →
Retrieval Top-k → Augmentation du prompt → Génération (Groq, openai/gpt-oss-120b)

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scriptsctivate
pip install -r requirements.txt
```

## Configuration
1. Obtenir une clé API gratuite : https://console.groq.com/keys
2. `cp .env.example .env` puis coller la clé dans `.env` (NE JAMAIS commiter `.env`)

## Corpus
Placer les 4 PDF dans `data/raw/` — liens de téléchargement et licences : voir `data/LIENS_CORPUS.md`.

## Utilisation
```bash
python ingest.py          # construction de l'index Chroma (une fois)
streamlit run app.py      # lancement de l'interface
```

## Structure
Voir `src/` : `loader.py`, `chunker.py`, `embeddings.py`, `vectorstore.py`, `retriever.py`, `generator.py`
