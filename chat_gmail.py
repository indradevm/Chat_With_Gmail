import os
import json
import streamlit as st

st.set_page_config(
    page_title="Chat with Gmail",
    page_icon="📧",
    layout="centered",
)

# Load Gemini API key
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

import gemini_provider
from embedchain import App
from embedchain.loaders.gmail import GmailReader
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request


# Preserve the original local Gmail authentication method.
_original_get_credentials = GmailReader._get_credentials


def cloud_gmail_credentials():
    """Use Streamlit Secrets in the cloud, or local OAuth otherwise."""

    try:
        gmail_secrets = st.secrets["gmail"]
    except Exception:
        return _original_get_credentials()

    credentials_info = json.loads(gmail_secrets["credentials_json"])
    token_info = json.loads(gmail_secrets["token_json"])

    oauth_config = (
        credentials_info.get("installed")
        or credentials_info.get("web")
    )

    if not oauth_config:
        raise ValueError("Invalid Google OAuth credentials configuration.")

    token_info.setdefault("client_id", oauth_config["client_id"])
    token_info.setdefault("client_secret", oauth_config["client_secret"])
    token_info.setdefault(
        "token_uri",
        oauth_config.get(
            "token_uri",
            "https://oauth2.googleapis.com/token",
        ),
    )

    creds = Credentials.from_authorized_user_info(
        token_info,
        scopes=GmailReader.SCOPES,
    )

    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            raise RuntimeError(
                "Gmail credentials are invalid. Reauthorize your Google account."
            )

    return creds


GmailReader._get_credentials = staticmethod(cloud_gmail_credentials)

st.title("Chat with your Gmail Inbox")
st.caption("Ask questions about your emails using Google Gemini.")

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not configured.")
    st.stop()


@st.cache_resource
def initialize_app():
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

    app.add("in:inbox", data_type="gmail")
    return app


if st.button("Connect and load Gmail", type="primary"):
    st.session_state["start_chat"] = True


if st.session_state.get("start_chat", False):
    try:
        with st.spinner("Connecting to Gmail and loading emails..."):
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