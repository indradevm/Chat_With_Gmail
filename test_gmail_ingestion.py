
import gemini_provider
from embedchain import App

app = App.from_config(
    config={
        "llm": {
            "provider": "google",
            "config": {"model": "gemini-3.5-flash-lite"},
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
            "config": {"dir": "./chroma_db"},
        },
    }
)

print("Starting Gmail ingestion...")

app.add("in:inbox", data_type="gmail")

print("Gmail ingestion completed.")

print("Documents in ChromaDB:", app.db.count())

results = app.search(
    query="Internshala internship emails",
    num_documents=5,
)

print("Search results:", results)
