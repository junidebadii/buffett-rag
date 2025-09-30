from unittest.mock import Mock, patch
from buffett_rag.pipeline.rag_pipeline import RAGPipeline


@patch("buffett_rag.generation.llm.ChatOpenAI")
@patch("buffett_rag.embeddings.langchain_embedder.OpenAIEmbeddings")
@patch("requests.get")
def test_pipeline_smoke_test(
    mock_requests_get, mock_embeddings, mock_llm, mock_settings
):
    """Smoke test with mocked OpenAI calls"""
    # Mock HTTP request for PDF download
    mock_response = Mock()
    mock_response.content = b"test pdf content"
    mock_requests_get.return_value = mock_response

    # Mock the LLM response
    mock_llm_response = Mock()
    mock_llm_response.content = "Test answer with citation (Buffett Letters, p. 1)"
    mock_llm.return_value.invoke.return_value = mock_llm_response

    # Mock the embeddings
    mock_embeddings.return_value = Mock()

    # Mock vector store
    with patch("buffett_rag.storage.vector_store.FAISS") as mock_faiss, patch(
        "buffett_rag.data.loader.PyPDFLoader"
    ) as mock_pdf_loader, patch("pathlib.Path.exists", return_value=False):
        mock_vector_store = Mock()
        mock_vector_store.similarity_search_with_score.return_value = [
            (Mock(page_content="Test content", metadata={"page": 0}), 0.9)
        ]
        mock_faiss.from_documents.return_value = mock_vector_store
        mock_vector_store.as_retriever.return_value = Mock()

        # Mock PDF loader
        mock_pdf_loader.return_value.load.return_value = [
            Mock(page_content="Test content", metadata={"page": 0})
        ]

        pipeline = RAGPipeline(mock_settings)
        pipeline.build_index()

        result = pipeline.query("Test question?")

        assert result.answer is not None
        assert len(result.retrieved_chunks) > 0
        assert len(result.citations) > 0


def test_citation_formatting():
    """Test citation format: (Buffett Letters, p. X)"""
    from buffett_rag.retrieval.citations import CitationFormatter

    formatter = CitationFormatter()

    # Test single page
    result = formatter.format_citation([36])  # 0-based
    assert result == "(Buffett Letters, p. 37)"  # 1-based

    # Test multiple consecutive pages
    result = formatter.format_citation([36, 37])  # 0-based
    assert result == "(Buffett Letters, pp. 37–38)"  # 1-based
