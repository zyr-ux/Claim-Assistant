from collections.abc import Callable

import httpx
from google.genai.types import EmbedContentConfig, HttpOptions, HttpRetryOptions
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from claim_assistant.config.settings import GEMINI_CHAT_MODEL, GEMINI_EMBEDDING_MODEL

GEMINI_TIMEOUT_SECONDS = 15
GEMINI_MAX_ATTEMPTS = 3


def build_chat_model(*, request_hook: Callable[[httpx.Request], None] | None = None) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        temperature=0,
        timeout=GEMINI_TIMEOUT_SECONDS,
        max_retries=GEMINI_MAX_ATTEMPTS,
        client_args={"event_hooks": {"request": [request_hook]}} if request_hook else None,
    )


class _GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    # the embedding adapter does not forward its request_options to the SDK
    def _build_config(
        self,
        *,
        task_type: str | None = None,
        title: str | None = None,
        output_dimensionality: int | None = None,
    ) -> EmbedContentConfig:
        config = super()._build_config(task_type=task_type, title=title, output_dimensionality=output_dimensionality)
        config.http_options = HttpOptions(
            timeout=GEMINI_TIMEOUT_SECONDS * 1000,
            retry_options=HttpRetryOptions(attempts=GEMINI_MAX_ATTEMPTS),
        )
        return config


def build_embeddings() -> GoogleGenerativeAIEmbeddings:
    return _GeminiEmbeddings(model=GEMINI_EMBEDDING_MODEL)
