
from google import genai
from google.genai import types
import os

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is not configured")

client = genai.Client(api_key=api_key)

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents="This is a test email about a software engineering internship.",
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT"
    )
)

embedding = response.embeddings[0].values

print("Gemini embedding successful!")
print("Embedding dimensions:", len(embedding))
print("First five values:", embedding[:5])
