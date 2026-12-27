"""Streamlit entry point. A form submission is the only way to call Gemini."""
import json
from dataclasses import asdict

import streamlit as st

from config import INDEX, ROOT, load_settings
from llm.gemini import OutputError, ProviderError, create_model
from orchestrator import run_research
from rag.retriever import open_index

st.set_page_config(page_title="Agricultural research workspace", page_icon="🌱", layout="wide")
st.html((ROOT / "ui/header.html").read_text(encoding="utf8"))


def show_report(report):
    st.subheader("Research result")
    st.text(report.question)
    st.caption(f"{report.status.replace('_', ' ').title()} · {len(report.searches)} local searches")
    for message in report.limitations:
        st.info(message)
    for item in report.items:
        st.markdown(f"**{item.kind.title()}**")
        st.text(item.text)
        st.caption("Sources · " + ", ".join(item.sources))
    cited = {key for item in report.items for key in item.sources}
    for key, chunk in report.passages.items():
        if key in cited:
            with st.expander(f"{key} · {chunk.file_name} · page {chunk.page_number}"):
                st.text(chunk.text)
                st.caption(chunk.chunk_id)
                if chunk.source_url:
                    st.text(str(chunk.source_url))
    if report.decisions:
        with st.expander("Scientific review · draft item decisions"):
            st.text("\n".join(report.decisions))
    st.download_button("Download report JSON", json.dumps(asdict(report), default=lambda x:
                       x.model_dump(mode="json"), indent=2), file_name="report.json",
                       mime="application/json", on_click="ignore")


try:
    settings = load_settings()
    index = open_index(INDEX, settings) if (INDEX / "chroma.sqlite3").exists() else None
    indexed = bool(index and index.store.get(limit=1, include=[])["ids"])
except Exception:
    st.error("Cannot open the local configuration or Chroma index. Check setup in README.md.")
    st.stop()

left, right = st.columns([1.9, 1], gap="large")
configured = bool(settings.google_api_key.get_secret_value().strip())
with right:
    st.markdown("#### Research setup")
    st.text("Research · Analysis · Review")
    st.caption(settings.gemini_model)
    if not configured:
        st.warning("Set GOOGLE_API_KEY in .env.")
    st.markdown("**Local evidence**")
    st.caption("Indexed passages available" if indexed else "No indexed passages")
    st.caption(f"{settings.retrieval_top_k} passages per search · 2 searches maximum")
    if not indexed:
        st.code("python -m rag ingest approved.pdf")
    st.button("Recheck setup")

with left:
    with st.form("research"):
        question = st.text_area("Research question", max_chars=2000, height=130,
                                placeholder="How does soil bulk density affect root growth?")
        crop = st.text_input("Crop (optional)", max_chars=80)
        consent = st.checkbox("I authorize sending the question, crop context and retrieved passages to Gemini.")
        submitted = st.form_submit_button("Run research", type="primary", width="stretch",
                                          disabled=not (configured and indexed))
    st.caption("Research prototype · Confirm field decisions with a qualified agricultural expert.")

if submitted:
    query = question.strip() + (f"\nCrop context: {crop.strip()}" if crop.strip() else "")
    previous = st.session_state.get("latest")
    if previous and previous.items and previous.question == query and consent:
        st.info("Showing the existing result. Clear it before repeating the request.")
    else:
        st.session_state.pop("latest", None)
        if not question.strip() or len(query) > 2000:
            st.error("Enter a question. Include crop context within the 2,000 character limit.")
        elif not consent:
            st.error("Authorization is required before sending data.")
        elif configured and indexed:
            try:
                with st.status("Running research", expanded=True) as status:
                    result = run_research(query, create_model(settings), index, status.text)
                    status.update(label="Research finished", state="complete", expanded=False)
                st.session_state.latest = result
            except ProviderError as error:
                st.error(f"Provider failure · {error} No answer released.")
            except OutputError as error:
                st.error(f"Structured output failure · {error} No answer released.")
            except Exception:
                st.error("Local workflow failed. Check the index and application setup. No answer released.")

if "latest" in st.session_state:
    if st.button("Clear session result"):
        del st.session_state.latest
        st.rerun()
    show_report(st.session_state.latest)
