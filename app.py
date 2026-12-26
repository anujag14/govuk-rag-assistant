"""Streamlit app: ask a question, see the answer and its sources."""
import streamlit as st

from src.answer import DISCLAIMER, answer
from src.retrieve import Retriever, load_chunks

st.set_page_config(page_title="GOV.UK guidance assistant", page_icon="📄")
st.title("GOV.UK guidance assistant")
st.caption(DISCLAIMER)


@st.cache_resource
def get_retriever():
    return Retriever(load_chunks())


question = st.text_input("Ask a question about the guidance")
if question:
    result = answer(question, get_retriever())
    st.write(result["answer"])
    if result["sources"]:
        with st.expander("Sources"):
            for s in result["sources"]:
                st.markdown(f"[{s['n']}] [{s['section']}]({s['url']}) (match {s['score']})")
