from embedchain.loaders.gmail import GmailReader
import os
import time

from google import genai
from google.genai import types, errors

from embedchain.config.llm.base import BaseLlmConfig
from embedchain.config.embedder.google import GoogleAIEmbedderConfig
from embedchain.llm.base import BaseLlm
from embedchain.embedder.base import BaseEmbedder
from embedchain.factory import LlmFactory, EmbedderFactory


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not configured.")


class GeminiLlm(BaseLlm):

    def __init__(self, config=None):
        super().__init__(config or BaseLlmConfig())
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def get_llm_model_answer(self, prompt):
        response = self.client.models.generate_content(
            model=self.config.model or "gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
            ),
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text


class GeminiEmbeddingFunction:

    def __init__(self, config):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = config.model or "gemini-embedding-001"

    def __call__(self, input):
        texts = [input] if isinstance(input, str) else input
        all_embeddings = []

        batch_size = 5

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            while True:
                try:
                    response = self.client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type="SEMANTIC_SIMILARITY",
                            output_dimensionality=3072,
                        ),
                    )

                    all_embeddings.extend(
                        [item.values for item in response.embeddings]
                    )

                    print(
                        f"Embedded {len(all_embeddings)}/{len(texts)} chunks"
                    )
                    break

                except errors.APIError as error:
                    if error.code == 429  and retries < 3:
                        print("Gemini quota reached. Waiting 60 seconds...")
                        time.sleep(60)
                    else:
                        raise

        return all_embeddings


class GeminiEmbedder(BaseEmbedder):

    def __init__(self, config=None):
        config = config or GoogleAIEmbedderConfig(
            model="gemini-embedding-001",
            vector_dimension=3072,
        )

        super().__init__(config)

        self.set_embedding_fn(
            embedding_fn=GeminiEmbeddingFunction(config)
        )

        self.set_vector_dimension(
            vector_dimension=config.vector_dimension or 3072
        )


# Register custom Gemini providers with Embedchain
LlmFactory.provider_to_class["google"] = "gemini_provider.GeminiLlm"
EmbedderFactory.provider_to_class["google"] = "gemini_provider.GeminiEmbedder"


def load_five_emails(self):
    response = (
        self.service.users()
        .messages()
        .list(
            userId="me",
            q=self.query,
            maxResults=5,
        )
        .execute()
    )

    messages = response.get("messages", [])

    return [
        self._parse_email(self._get_email(message["id"]))
        for message in messages
    ]

GmailReader.load_emails = load_five_emails