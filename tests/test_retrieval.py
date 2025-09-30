from unittest.mock import Mock, patch
from langchain_core.documents import Document

from buffett_rag.retrieval.retriever import DocumentRetriever
from buffett_rag.storage.vector_store import VectorStoreManager


def test_document_retriever_initialization(mock_settings):
    """Test DocumentRetriever initialization with FAISS vector store"""
    # Mock FAISS vector store
    mock_vector_store = Mock()
    mock_retriever = Mock()
    mock_vector_store.as_retriever.return_value = mock_retriever

    retriever = DocumentRetriever(mock_vector_store, mock_settings)

    # Verify retriever was configured correctly
    mock_vector_store.as_retriever.assert_called_once_with(
        search_kwargs={"k": mock_settings.top_k}
    )
    assert retriever.retriever == mock_retriever


def test_document_retriever_retrieve(mock_settings):
    """Test document retrieval functionality"""
    # Mock FAISS vector store and retriever
    mock_vector_store = Mock()
    mock_retriever = Mock()
    mock_vector_store.as_retriever.return_value = mock_retriever

    # Mock retrieved documents
    mock_docs = [
        Document(page_content="Test content 1", metadata={"page": 5}),
        Document(page_content="Test content 2", metadata={"page": 7}),
    ]
    mock_retriever.get_relevant_documents.return_value = mock_docs

    retriever = DocumentRetriever(mock_vector_store, mock_settings)

    # Test retrieval
    query = "What is Buffett's investment philosophy?"
    result = retriever.retrieve(query)

    # Verify correct method was called
    mock_retriever.get_relevant_documents.assert_called_once_with(query)
    assert result == mock_docs
    assert len(result) == 2
    assert result[0].metadata["page"] == 5
    assert result[1].metadata["page"] == 7


def test_vector_store_manager_create_new_index(mock_settings):
    """Test creating a new FAISS index when none exists"""
    mock_embeddings = Mock()

    with patch("buffett_rag.storage.vector_store.FAISS") as mock_faiss, patch(
        "pathlib.Path.exists", return_value=False
    ):
        mock_vector_store = Mock()
        mock_faiss.from_documents.return_value = mock_vector_store

        manager = VectorStoreManager(mock_settings, mock_embeddings)
        mock_docs = [Document(page_content="Test", metadata={"page": 1})]

        result = manager.create_or_load_index(mock_docs)

        # Verify new index was created
        mock_faiss.from_documents.assert_called_once_with(mock_docs, mock_embeddings)
        mock_vector_store.save_local.assert_called_once()
        assert result == mock_vector_store


def test_vector_store_manager_load_existing_index(mock_settings):
    """Test loading an existing FAISS index"""
    mock_embeddings = Mock()

    with patch("buffett_rag.storage.vector_store.FAISS") as mock_faiss, patch(
        "pathlib.Path.exists", return_value=True
    ):
        mock_vector_store = Mock()
        mock_faiss.load_local.return_value = mock_vector_store

        manager = VectorStoreManager(mock_settings, mock_embeddings)
        mock_docs = [Document(page_content="Test", metadata={"page": 1})]

        result = manager.create_or_load_index(mock_docs)

        # Verify existing index was loaded
        mock_faiss.load_local.assert_called_once_with(
            str(mock_settings.index_dir),
            mock_embeddings,
            allow_dangerous_deserialization=True,
        )
        # Should not create new index
        mock_faiss.from_documents.assert_not_called()
        assert result == mock_vector_store
