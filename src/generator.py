"""Etapes 7-8 : Context Augmentation + Answer Generation (Groq API)."""
import os
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
SYSTEM_PROMPT = """Tu es CloudAdvisor, un assistant documentaire specialise dans le
AWS Well-Architected Framework. Regles :
1. Reponds UNIQUEMENT a partir du contexte fourni, en francais.
2. Si le contexte est insuffisant, dis-le clairement sans inventer.
3. Cite tes sources entre crochets [n] a la fin de chaque affirmation,
   par exemple [1] ou [2][3].
4. Sois concis et structure (listes a puces si pertinent)."""


def build_context(chunks: list) -> str:
    blocs = []
    for i, c in enumerate(chunks, start=1):
        blocs.append(f"[{i}] ({c['source']}, p. {c['page']})\n{c['text']}")
    return "\n\n".join(blocs)


def _extract_sources(answer: str, chunks: list) -> list:
    indices = {int(i) for i in re.findall(r"\[(\d+)\]", answer)}
    if not indices:  # fallback : toutes les sources du contexte
        indices = set(range(1, len(chunks) + 1))
    used = []
    for i in sorted(indices):
        if 1 <= i <= len(chunks):
            c = chunks[i - 1]
            used.append({"source": c["source"], "page": c["page"], "section": c.get("section", "")})
    return used


def generate_answer(question: str, chunks: list) -> dict:
    client = Groq()  # lit GROQ_API_KEY depuis l'environnement
    context = build_context(chunks)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Contexte :\n{context}\n\nQuestion : {question}"},
        ],
    )
    answer = response.choices[0].message.content
    return {"answer": answer, "sources": _extract_sources(answer, chunks)}
