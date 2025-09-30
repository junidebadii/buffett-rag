from langchain_openai import OpenAIEmbeddings

from buffett_rag.config.settings import Settings


class EmbeddingsManager:
    def __init__(self, settings: Settings):
        self.embeddings = OpenAIEmbeddings(
            model=settings.openai_embed_model, api_key=settings.openai_api_key
        )
