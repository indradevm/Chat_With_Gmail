
import tempfile

import gemini_provider  # Registers our custom Gemini providers
from embedchain import App


app = App.from_config(
    config={
        "llm": {
            "provider": "google",
            "config": {
                "model": "gemini-3.5-flash-lite",
                "temperature": 0.2,
                "max_tokens": 500,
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
                "dir": tempfile.mkdtemp(),
            },
        },
    }
)

print("Embedchain initialized successfully!")

# Add sample information to the knowledge base.
app.add(
    "The Chat with Gmail project uses Streamlit for its frontend, "
    "Gmail API for accessing emails, ChromaDB as its vector database, "
    "and Google Gemini for LLM generation and embeddings.",
    data_type="text",
)

print("Document successfully added to the knowledge base!")

# Ask a question about the stored information.
answer = app.query("Which vector database does this project use?")

print("\nQuestion: Which vector database does this project use?")
print("Answer:", answer)
