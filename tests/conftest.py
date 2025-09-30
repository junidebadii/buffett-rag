import pytest
from buffett_rag.config.settings import Settings


@pytest.fixture
def mock_settings():
    """Mock settings for testing"""
    return Settings(
        openai_api_key="test_key",
        openai_embed_model="text-embedding-3-small",
        openai_chat_model="gpt-4o-mini",
        doc_url="http://example.com/test.pdf",
        docs_dir="./test_data",
        index_dir="./test_cache",
        chunk_size=100,
        chunk_overlap=20,
        top_k=2,
        temperature=0.0,
    )


@pytest.fixture
def mock_document():
    """Mock LangChain document for testing"""
    from langchain_core.documents import Document

    return Document(
        page_content="This is a test document about Warren Buffett's investment philosophy.",
        metadata={"page": 0, "source": "test.pdf"},
    )
