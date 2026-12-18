"""CloudAdvisor — Assistant documentaire RAG (AWS Well-Architected Framework).

Lancement : streamlit run app.py
Prerequis : python ingest.py (une fois, apres avoir place les PDF dans data/raw/)
"""
import time
import streamlit as st

from src.vectorstore import get_collection, collection_size
from src.retriever import retrieve, TAU
from src.generator import generate_answer

st.set_page_config(page_title="CloudAdvisor — RAG AWS", page_icon="☁️")

# ---------- Session : historique des echanges ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Sidebar ----------
st.sidebar.title("⚙️ Paramètres")
top_k = st.sidebar.slider("Top-k chunks", min_value=3, max_value=8, value=5)
diag_mode = st.sidebar.checkbox("Mode diagnostic (afficher les chunks recupérés)", value=False)
tau = st.sidebar.slider("Seuil d'insuffisance (TAU)", 0.0, 1.0, TAU, 0.05)
st.sidebar.divider()
if st.sidebar.button("🗑️ Effacer l'historique"):
    st.session_state.history = []
    st.rerun()

st.title("☁️ CloudAdvisor")
st.caption("Question-réponse documentaire fondée sur le AWS Well-Architected Framework (RAG).")

# ---------- Verification de l'index ----------
nb_chunks = collection_size()
if nb_chunks == 0:
    st.warning(
        "Aucun index trouvé. Placez les PDF du corpus dans `data/raw/` "
        "(liens dans `data/LIENS_CORPUS.md`), puis lancez : `python ingest.py`"
    )
    st.stop()

st.success(f"Index chargé : {nb_chunks} chunks")

# ---------- Affichage de l'historique ----------
for h in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(h["question"])
    with st.chat_message("assistant"):
        if h.get("insufficient"):
            st.info(h["answer"])
        else:
            st.markdown(h["answer"])
            with st.expander("📚 Sources utilisées"):
                for s in h["sources"]:
                    st.markdown(f"- **{s['source']}**, p. {s['page']}"
                                + (f" — *{s['section']}*" if s.get("section") else ""))
        if diag_mode and h.get("chunks"):
            with st.expander("🔍 Mode diagnostic : chunks récupérés"):
                for c in h["chunks"]:
                    st.markdown(f"**score {c['score']}** — `{c['source']}` p.{c['page']}")
                    st.text(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))

# ---------- Saisie ----------
question = st.chat_input("Posez votre question (ex. Comment protéger les données au repos sur AWS ?)")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        t0 = time.time()
        collection = get_collection()
        ret = retrieve(collection, question, top_k=top_k, tau=tau)
        latency = time.time() - t0

        if ret["insufficient"]:
            msg = ("⚠️ **Information insuffisante** : le corpus ne permet pas de répondre "
                   f"de manière fiable (meilleur score : {ret['max_score']}).")
            st.info(msg)
            entry = {"question": question, "answer": msg, "insufficient": True,
                     "chunks": ret["chunks"], "sources": []}
        else:
            with st.spinner("Génération de la réponse…"):
                result = generate_answer(question, ret["chunks"])
            st.markdown(result["answer"])
            with st.expander("📚 Sources utilisées"):
                for s in result["sources"]:
                    st.markdown(f"- **{s['source']}**, p. {s['page']}"
                                + (f" — *{s['section']}*" if s.get("section") else ""))
            if diag_mode:
                with st.expander("🔍 Mode diagnostic : chunks récupérés"):
                    for c in ret["chunks"]:
                        st.markdown(f"**score {c['score']}** — `{c['source']}` p.{c['page']}")
                        st.text(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))
            entry = {"question": question, "answer": result["answer"], "insufficient": False,
                     "chunks": ret["chunks"], "sources": result["sources"]}
            st.caption(f"Retrieval + génération : {latency:.1f} s")

    st.session_state.history.append(entry)
