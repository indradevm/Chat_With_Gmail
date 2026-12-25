
import os
import json
import base64
from datetime import datetime, timezone

import streamlit as st

from embedchain import App
from embedchain.loaders.gmail import GmailReader

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Chat With Gmail",
    page_icon="📧",
    layout="wide"
)

GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

CHROMA_DIR = "./chroma_db"
SYNC_STATE_FILE = "sync_state.json"

MAX_EMAILS = 100


# ============================================================
# 2. GEMINI API CONFIGURATION
# ============================================================

if "GEMINI_API_KEY" in st.secrets:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
else:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("Google Gemini API key not found.")
    st.stop()

os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# ============================================================
# 3. GMAIL OAUTH AUTHENTICATION
# ============================================================

# Preserve Embedchain's original local OAuth method
original_get_credentials = GmailReader._get_credentials


def cloud_gmail_credentials():

    # Use Streamlit secrets when deployed
    if "gmail" in st.secrets:

        credentials_info = dict(st.secrets["gmail"])

        credentials = Credentials.from_authorized_user_info(
            credentials_info,
            GMAIL_SCOPES
        )

        if credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())

        return credentials

    # Otherwise use local credentials.json / token.json
    return original_get_credentials()


# Override GmailReader authentication
GmailReader._get_credentials = staticmethod(
    cloud_gmail_credentials
)


# ============================================================
# 4. INITIALIZE EMBEDCHAIN APP
# ============================================================

@st.cache_resource
def initialize_app():

    config = {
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
                "dir": CHROMA_DIR,
            },
        },
    }

    app = App.from_config(config=config)

    return app


# ============================================================
# 5. LOAD AND SAVE SYNC STATE
# ============================================================

def load_sync_state():

    if os.path.exists(SYNC_STATE_FILE):

        with open(SYNC_STATE_FILE, "r") as file:
            return json.load(file)

    return {
        "indexed_message_ids": [],
        "last_sync": None
    }


def save_sync_state(state):

    with open(SYNC_STATE_FILE, "w") as file:
        json.dump(state, file, indent=4)


# ============================================================
# 6. INDEX LATEST 100 GMAIL EMAILS
# ============================================================

def sync_new_emails(app):

    state = load_sync_state()

    indexed_ids = set(state["indexed_message_ids"])

    # Connect to Gmail API
    service = GmailReader._initialize_service()

    reader = GmailReader(
        query="in:inbox",
        service=service
    )

    # Fetch only the latest 100 inbox emails
    response = service.users().messages().list(
        userId="me",
        q="in:inbox",
        maxResults=MAX_EMAILS
    ).execute()

    messages = response.get("messages", [])[:MAX_EMAILS]

    if not messages:
        st.info("No emails found in your inbox.")
        return 0

    new_email_count = 0
    skipped_count = 0
    failed_count = 0

    progress_bar = st.progress(0)

    status_text = st.empty()

    total_messages = len(messages)

    for index, message in enumerate(messages):

        message_id = message["id"]

        # Skip previously indexed emails
        if message_id in indexed_ids:

            skipped_count += 1

            progress_bar.progress(
                (index + 1) / total_messages
            )

            continue

        try:

            status_text.text(
                f"Indexing email {index + 1} of {total_messages}..."
            )

            # Fetch email from Gmail
            raw_message = service.users().messages().get(
                userId="me",
                id=message_id,
                format="raw"
            ).execute()

            # Decode email content
            email_bytes = base64.urlsafe_b64decode(
                raw_message["raw"]
            )

            # Parse email
            email_data = reader._parse_email(email_bytes)

            # Prepare email text
            email_content = f"""
Subject: {email_data['subject']}

From: {email_data['from']}

To: {email_data['to']}

Date: {email_data['date']}

Body:
{email_data['body']}
"""

            # Add email to ChromaDB
            app.add(
                email_content,
                data_type="text",
                metadata={
                    "gmail_message_id": message_id,
                    "subject": email_data["subject"],
                    "from": email_data["from"],
                    "date": email_data["date"],
                }
            )

            # Update duplicate tracking only after success
            indexed_ids.add(message_id)

            state["indexed_message_ids"] = list(indexed_ids)

            save_sync_state(state)

            new_email_count += 1

        except Exception as error:

            failed_count += 1

            st.warning(
                f"Could not index email {message_id}: {error}"
            )

        progress_bar.progress(
            (index + 1) / total_messages
        )

    # Update last sync time
    state["indexed_message_ids"] = list(indexed_ids)

    state["last_sync"] = datetime.now(
        timezone.utc
    ).isoformat()

    save_sync_state(state)

    status_text.empty()

    st.success(
        f"Indexing completed! "
        f"{new_email_count} new emails indexed."
    )

    st.info(
        f"Already indexed: {skipped_count} | "
        f"Failed: {failed_count}"
    )

    return new_email_count



# ============================================================
# 7. DIRECT GMAIL API RETRIEVAL
# ============================================================

def get_latest_emails(limit=5):

    service = GmailReader._initialize_service()

    # Fetch the most recent inbox messages
    response = service.users().messages().list(
        userId="me",
        q="in:inbox",
        maxResults=limit
    ).execute()

    messages = response.get("messages", [])

    emails = []

    for message in messages:

        # Fetch message metadata
        email = service.users().messages().get(
            userId="me",
            id=message["id"],
            format="metadata",
            metadataHeaders=["Subject", "From", "To", "Date"]
        ).execute()

        headers = email.get("payload", {}).get("headers", [])

        header_data = {
            header["name"].lower(): header["value"]
            for header in headers
        }

        # Gmail internalDate is a Unix timestamp in milliseconds
        internal_date = int(email["internalDate"])

        received_at = datetime.fromtimestamp(
            internal_date / 1000,
            tz=timezone.utc
        ).astimezone()

        emails.append({
            "id": email["id"],
            "subject": header_data.get("subject", "No subject"),
            "from": header_data.get("from", "Unknown sender"),
            "to": header_data.get("to", "Unknown recipient"),
            "date": received_at.strftime("%d %B %Y, %I:%M %p %Z"),
            "internal_date": internal_date
        })

    # Sort using Gmail's actual internal timestamp
    emails.sort(
        key=lambda email: email["internal_date"],
        reverse=True
    )

    return emails


# ============================================================
# 8. INTENT DETECTION
# ============================================================

def detect_intent(question):

    question = question.lower().strip()

    chronological_keywords = [
        "latest email",
        "newest email",
        "most recent email",
        "last email",
        "latest mail",
        "newest mail",
        "most recent mail",
        "last mail",
        "recent emails",
        "recent mails",
        "latest emails",
        "latest mails",
    ]

    chronological_details = [
        "when did i receive",
        "when was my latest",
        "who sent my latest",
        "who sent the latest",
        "date of my latest",
        "date of the latest",
        "most recently received",
    ]

    if any(keyword in question for keyword in chronological_keywords):
        return "gmail"

    if any(keyword in question for keyword in chronological_details):
        return "gmail"

    return "rag"


# ============================================================
# 9. ANSWER CHRONOLOGICAL QUESTIONS
# ============================================================

def answer_from_gmail(question):

    question_lower = question.lower()

    # Fetch latest five messages directly from Gmail
    emails = get_latest_emails(limit=5)

    if not emails:
        return "No emails found in your inbox."

    latest = emails[0]

    # Questions about the latest email
    if any(word in question_lower for word in [
        "who sent", "sender", "from whom"
    ]):
        return (
            f"Your latest email was sent by: {latest['from']}\n\n"
            f"Subject: {latest['subject']}\n"
            f"Received: {latest['date']}"
        )

    if any(word in question_lower for word in [
        "when", "date", "time"
    ]):
        return (
            f"You received your latest email on "
            f"{latest['date']}.\n\n"
            f"Subject: {latest['subject']}\n"
            f"Sender: {latest['from']}"
        )

    # Questions asking for multiple recent emails
    if any(word in question_lower for word in [
        "emails", "mails", "five", "5"
    ]):
        result = "Your most recent emails:\n\n"

        for index, email in enumerate(emails, start=1):
            result += (
                f"{index}. **{email['subject']}**\n"
                f"   From: {email['from']}\n"
                f"   Received: {email['date']}\n\n"
            )

        return result

    # Default: latest email details
    return (
        f"Your latest email:\n\n"
        f"Subject: {latest['subject']}\n\n"
        f"From: {latest['from']}\n\n"
        f"To: {latest['to']}\n\n"
        f"Received: {latest['date']}"
    )


# ============================================================
# 7. STREAMLIT USER INTERFACE
# ============================================================

st.title("Chat With Gmail")

st.caption(
    "Index your latest 100 Gmail inbox emails and ask questions about them."
)

# Initialize application
app = initialize_app()


# ------------------------------------------------------------
# INDEX EMAILS BUTTON
# ------------------------------------------------------------

if st.button("Index Emails", type="primary"):

    try:

        with st.spinner("Connecting to Gmail..."):

            sync_new_emails(app)

        # Enable chat after indexing completes
        st.session_state["ready_to_chat"] = True

    except Exception as error:

        st.error(f"Indexing failed: {error}")


# ------------------------------------------------------------
# CHAT INTERFACE
# ------------------------------------------------------------

if st.session_state.get("ready_to_chat", False):

    st.divider()

    st.subheader("Ask Questions About Your Emails")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What are the important emails I received recently?"
    )

    
if st.button("Ask"):

    if question.strip():

        try:

            with st.spinner("Searching your emails..."):

                intent = detect_intent(question)

                if intent == "gmail":

                    st.caption("Retrieval: Direct Gmail API")

                    answer = answer_from_gmail(question)

                else:

                    st.caption("Retrieval: ChromaDB + Gemini (RAG)")

                    answer = app.query(question)

            st.subheader("Answer")

            st.write(answer)

        except Exception as error:

            st.error(f"Query failed: {error}")

    else:

        st.warning("Please enter a question.")

