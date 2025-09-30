from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # OpenAI Configuration
    openai_api_key: str
    openai_embed_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Document Configuration
    doc_url: str = (
        "https://www.ivey.uwo.ca/media/2975913/buffett-partnership-letters.pdf"
    )
    docs_dir: Path = Path("./data")
    index_dir: Path = Path("./.cache/index")

    # Processing Configuration
    chunk_size: int = 1200
    chunk_overlap: int = 150
    top_k: int = 4
    temperature: float = 0.0

    class Config:
        env_file = ".env"
