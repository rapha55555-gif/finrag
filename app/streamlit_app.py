"""Web demo: `streamlit run app/streamlit_app.py`."""

import re
from pathlib import Path

import streamlit as st

from finrag.generate import MissingKeyError, make_generator
from finrag.index import HybridIndex
from finrag.pipeline import RAG

INDEX_DIR = Path("data/index")
MODELS = {
    "claude": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    "mistral": ["mistral-large-4-0", "mistral-small-latest"],
    "ollama": ["gpt-oss:20b", "mistral-small3.2"],
}

st.set_page_config(page_title="finrag - annual report analyst", page_icon="📊", layout="wide")


def plain(text: str) -> str:
    """Show report text literally: `$` would start LaTeX, `*` and `_` emphasis, a leading
    `-` a list."""
    return re.sub(r"^([-+])", r"\\\1", re.sub(r"([\\$*_`#])", r"\\\1", text.strip()))


@st.cache_resource
def load_index() -> HybridIndex:
    return HybridIndex.load(INDEX_DIR)


if not (INDEX_DIR / "chunks.jsonl").exists():
    st.error("No index found. Put PDFs in `data/raw/` and run `finrag ingest` first.")
    st.stop()

index = load_index()

# Optional URL parameters make a question shareable: ?q=...&company=LVMH&backend=ollama
params = st.query_params
companies = ["All companies", *index.companies]
backends = list(MODELS)

with st.sidebar:
    st.header("Settings")
    company = st.selectbox(
        "Company",
        companies,
        index=companies.index(params["company"]) if params.get("company") in companies else 0,
    )
    backend = st.radio(
        "Backend",
        backends,
        index=backends.index(params["backend"]) if params.get("backend") in backends else 0,
        horizontal=True,
    )
    model = st.selectbox("Model", MODELS[backend])
    top_k = st.slider("Excerpts retrieved", 3, 15, 8)
    show_hits = st.checkbox("Show retrieved excerpts")
    st.caption(f"{len(index.chunks)} chunks · {len(index.companies)} companies")

st.title("Annual report analyst")
st.caption("Answers come only from the reports, with the page of every source.")

question = st.text_input(
    "Question",
    value=params.get("q", ""),
    placeholder="Quel est le chiffre d'affaires 2025 de ... ?",
)
if question:
    try:
        generator = make_generator(backend, model)
    except (MissingKeyError, ImportError) as exc:
        st.error(f"The {backend} backend is not ready: {exc}. See the README (API keys).")
        st.stop()
    rag = RAG(index, generator, top_k=top_k)
    with st.spinner("Searching the reports..."):
        result = rag.ask(question, company=None if company == "All companies" else company)
    answer = result.answer

    if answer.not_found:
        st.warning("The answer is not in the retrieved excerpts.")
    elif answer.refused:
        st.error(answer.text)
    else:
        st.markdown(answer.text)

    for n, cit in enumerate(answer.citations, start=1):
        with st.expander(f"[{n}] {cit.company}, page {cit.page}"):
            st.markdown(f"> {plain(cit.quote)}" if cit.quote else "(cited excerpt)")

    cols = st.columns(3)
    cols[0].metric("Tokens in / out", f"{answer.input_tokens} / {answer.output_tokens}")
    cols[1].metric("Cost", f"${answer.cost_usd:.4f}")
    cols[2].metric("Latency", f"{answer.latency_s:.1f} s")
    st.caption(f"Model: {answer.model}")

    if show_hits:
        st.subheader("Retrieved excerpts")
        for hit in result.hits:
            st.markdown(f"**{hit.rank}. {hit.chunk.label}** (score {hit.score:.3f})")
            st.caption(plain(hit.chunk.text))
