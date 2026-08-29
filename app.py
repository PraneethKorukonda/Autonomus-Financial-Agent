"""
app.py
Streamlit dashboard for the multi-agent financial research engine.

Run:
    streamlit run app.py
"""

import streamlit as st
from graph import run_query

st.set_page_config(page_title="Autonomous Financial Research Agent", layout="wide")
st.title("📊 Autonomous Multi-Agent Financial Research Engine")

st.markdown(
    "Ask a question about the ingested SEC filing. The **Researcher** agent "
    "pulls context from the filing (via Qdrant) and the live web (via "
    "Tavily), then a **Critic** agent reviews the draft before it's shown "
    "to you."
)

question = st.text_area(
    "Your question",
    placeholder=(
        "What are the primary risk factors mentioned in the SEC filing "
        "regarding supply chain, and has there been any news this week "
        "confirming those risks?"
    ),
    height=100,
)

if st.button("Run Analysis", type="primary"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Agents are working..."):
            try:
                result = run_query(question)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        st.subheader("Final Answer")
        st.write(result["draft"])

        st.subheader(f"Editor Review (after {result['revision_count']} draft(s))")
        st.info(result["critique"])

        with st.expander("Filing excerpts used"):
            st.text(result["doc_context"])
        with st.expander("Web search context used"):
            st.text(result["web_context"])
