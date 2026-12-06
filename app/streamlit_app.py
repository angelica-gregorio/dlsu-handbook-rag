"""Streamlit demo.  Run: streamlit run app/streamlit_app.py"""

import streamlit as st

from handbook_rag.pipeline import RAGPipeline

st.set_page_config(page_title="DLSU Handbook Assistant", page_icon="📘")
st.title("📘 DLSU Student Handbook Assistant")
st.caption(
    "Answers come only from the DLSU student handbook, with section citations. "
    "Unofficial student project; always confirm with the official handbook."
)


@st.cache_resource(show_spinner="Loading models...")
def pipeline() -> RAGPipeline:
    return RAGPipeline()


EXAMPLES = [
    "How many absences am I allowed before I get a failing grade?",
    "What is the process for a leave of absence?",
    "What counts as a major offense?",
]

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Try asking")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

question = st.chat_input("Ask about policies, grades, discipline...") or st.session_state.pop(
    "pending", None
)
if question:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            ans = pipeline().answer(question)
        st.markdown(ans.answer)
        if ans.citations:
            st.markdown("**Sources:** " + "; ".join(ans.citations))
        with st.expander("Retrieved passages"):
            for i, r in enumerate(ans.contexts, start=1):
                st.markdown(f"**[{i}] {r.chunk.citation}** · score {r.score:.3f}")
                st.write(r.chunk.text)
    st.session_state.history += [("user", question), ("assistant", ans.answer)]
