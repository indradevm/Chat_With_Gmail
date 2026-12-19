
import os
import streamlit as st

# Register custom Gemini providers before importing/initializing the app.
import gemini_provider

from embedchain import App


st.set_page_config(
    page_title="Chat with Gmail",
    page_icon="📧",
    layout="centered",
)

st.title("Chat with your Gmail Inbox")
st.caption("Ask questions about your emails using Google Gemini.")


@st.cache_resource
def initialize_app():
    """Initialize Embedchain and ingest Gmail emails once."""

    app = App.from_config(
        config={
            "llm": {
                "provider": "google",
                "config": {
                    "model": "gemini-3.5-flash-lite",
                    "temperature": 0.2,
                    "max_tokens": 1000,
                },
            },
            "embedder": {
                "provider": "google",
                "config": {
                    "model": "gemini-embedding-001",
                    "vector_dimension": 3072,
                },
            },
            "vectordb": {
                "provider": "chroma",
                "config": {
                    "dir": "./chroma_db",
                },
            },
        }
    )

    # Ingest inbox emails into the knowledge base.
    app.add("in:inbox", data_type="gmail")

    return app


if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not configured.")
    st.stop()


if st.button("Connect and load Gmail", type="primary"):
    st.session_state["start_chat"] = True


if st.session_state.get("start_chat", False):

    try:
        with st.spinner("Connecting to Gmail and loading your emails..."):
            app = initialize_app()

        st.success("Your Gmail knowledge base is ready!")

        question = st.text_input(
            "Ask a question about your emails",
            placeholder="What are the latest internship emails about?",
        )

        if question:
            with st.spinner("Searching your emails..."):
                answer = app.query(question)

            st.markdown("### Answer")
            st.write(answer)

    except Exception as error:
        st.error(f"Something went wrong: {error}")
        st.exception(error)
