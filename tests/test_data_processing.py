from unittest.mock import Mock, patch, mock_open
from pathlib import Path

from buffett_rag.data.loader import BuffettLettersLoader
from buffett_rag.data.processor import DocumentProcessor


def test_pdf_loader_download(mock_settings):
    """Test PDF download functionality"""
    loader = BuffettLettersLoader(mock_settings)

    with (
        patch("requests.get") as mock_get,
        patch("builtins.open", mock_open()),
        patch.object(Path, "exists", return_value=False),
    ):
        mock_response = Mock()
        mock_response.content = b"test pdf content"
        mock_get.return_value = mock_response

        result = loader.download_pdf()

        mock_get.assert_called_once_with(mock_settings.doc_url, timeout=30)
        mock_response.raise_for_status.assert_called_once()
        assert str(result).endswith("buffett_partnership_letters.pdf")


def test_document_processor_chunking(mock_settings, mock_document):
    """Test document chunking preserves metadata"""
    processor = DocumentProcessor(mock_settings)

    with patch.object(processor.splitter, "split_documents") as mock_split:
        mock_split.return_value = [mock_document]

        result = processor.chunk_documents([mock_document])

        assert len(result) == 1
        assert "page" in result[0].metadata
        mock_split.assert_called_once_with([mock_document])
