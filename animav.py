import os
import re
import rdflib
import streamlit as st
from langchain_ollama import ChatOllama

SCHEMA_FILE = "anime.ttl"
POPULATED_FILE = "animap_out.ttl"
MERGED_KG_FILE = "anime_full_kg.ttl"
OLLAMA_MODEL = "qwen2.5:3b"

@st.cache_resource
def load_graph():
    g = rdflib.Graph()
    if os.path.exists(MERGED_KG_FILE):
        g.parse(MERGED_KG_FILE, format="turtle")
    else:
        if os.path.exists(SCHEMA_FILE):
            g.parse(SCHEMA_FILE, format="turtle")
        if os.path.exists(POPULATED_FILE):
            g.parse(POPULATED_FILE, format="turtle")
        g.serialize(destination=MERGED_KG_FILE, format="turtle")
    return g

def clean_sparql(text: str) -> str:
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text.strip())
    match = re.search(r"(PREFIX\s+.*|SELECT\s+.*)", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()

PROMPT_SPARQL = """Write ONE valid SPARQL SELECT query for the Anime Knowledge Graph.
Do NOT write explanations or markdown backticks. Stop immediately after the closing brace }}.

Prefixes:
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

Classes: :anime, :tvSeries, :animeMovie, :ova, :studio, :genre, :producer, :licensor, :releaseSeason
Object Properties: :producedByStudio, :hasGenre, :hasProducer, :licensedBy, :airedInSeason
Datatype Properties: :hasTitle, :ratingScore, :episodeCount, :popularityRank, :scoreRank, :airingStatus, :sourceMaterial
Labels: :studio, :genre, :producer, :licensor, :releaseSeason have rdfs:label.

Example:
Question: Anime apa saja yang diproduksi oleh studio MAPPA beserta skor ratingnya?
PREFIX : <http://example.org/anime#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?title ?score WHERE {{
    ?anime :producedByStudio ?studio ; :hasTitle ?title ; :ratingScore ?score .
    ?studio rdfs:label ?name .
    FILTER(CONTAINS(LCASE(STR(?name)), "mappa"))
}}

Question: {question}
SPARQL:"""

st.set_page_config(page_title="AniTune KGQA", layout="centered")
st.title("AniTune KGQA — Local LLM + RDF Knowledge Graph")
st.caption(f"Model Lokal: `{OLLAMA_MODEL}` | Graf: `{MERGED_KG_FILE}` (528 Entitas)")

g = load_graph()

llm = ChatOllama(
    base_url="http://localhost:11434",
    model=OLLAMA_MODEL,
    temperature=0.3,
    repeat_penalty=1.3,
    num_predict=180,
    stop=["```", "\n\nQuestion:", "Explanation:"]
)

sample_questions = [
    "Anime apa saja yang diproduksi oleh studio MAPPA beserta skor ratingnya?",
    "Sebutkan anime bergenre Action dengan ratingScore di atas 8.5!",
    "Anime bertipe tvSeries apa saja yang memiliki episodeCount lebih dari 50?",
    "Anime apa saja yang tayang pada musim Fall 2022?"
]

selected_sample = st.selectbox("Pilih contoh pertanyaan (atau ketik manual di bawah):", [""] + sample_questions)
user_query = st.text_input("Pertanyaan Anda:", value=selected_sample)

if st.button("Tanyakan ke Knowledge Graph") and user_query.strip():
    with st.spinner("Membangkitkan SPARQL & mengeksekusi ke graf..."):
        try:
            # 1. Generate SPARQL
            raw_out = llm.invoke(PROMPT_SPARQL.format(question=user_query)).content
            sparql_query = clean_sparql(raw_out)

            # 2. Eksekusi langsung ke RDFLib Graph
            qres = g.query(sparql_query)
            rows = []
            for row in qres:
                rows.append(", ".join([f"{var}: {val}" for var, val in zip(qres.vars, row)]))

            # 3. Verbalisasi jawaban dari fakta hasil kueri
            if not rows:
                st.warning("Kueri berhasil dieksekusi, namun tidak ditemukan data yang cocok di graf.")
            else:
                context = "\n".join(rows[:15])
                ans_prompt = f"Jawab pertanyaan berikut secara singkat dalam bahasa Indonesia HANYA berdasarkan data ini:\n{context}\n\nPertanyaan: {user_query}"
                final_answer = llm.invoke(ans_prompt).content
                st.subheader("Jawaban:")
                st.write(final_answer)
                st.caption(f"Ditemukan {len(rows)} baris hasil dari Knowledge Graph.")

            with st.expander("Lihat Kueri SPARQL yang Dibangkitkan LLM"):
                st.code(sparql_query, language="sparql")
        except Exception as e:
            st.error(f"Gagal mengeksekusi kueri SPARQL: {e}")