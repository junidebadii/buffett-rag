from langchain_core.documents import Document

from buffett_rag.retrieval.citations import CitationFormatter


def test_format_citation_single_page():
    """Test citation formatting for single page"""
    formatter = CitationFormatter()

    # Test 0-based to 1-based conversion
    result = formatter.format_citation([5])  # 0-based input
    assert result == "(Buffett Letters, p. 6)"  # 1-based output


def test_format_citation_consecutive_pages():
    """Test citation formatting for consecutive pages"""
    formatter = CitationFormatter()

    result = formatter.format_citation([5, 6, 7])  # 0-based input
    assert result == "(Buffett Letters, pp. 6–8)"  # 1-based output


def test_format_citation_non_consecutive_pages():
    """Test citation formatting for non-consecutive pages"""
    formatter = CitationFormatter()

    result = formatter.format_citation([5, 7, 10])  # 0-based input
    assert result == "(Buffett Letters, pp. 6, 8, 11)"  # 1-based output


def test_extract_page_numbers():
    """Test page number extraction from documents"""
    formatter = CitationFormatter()

    docs = [
        Document(page_content="Content 1", metadata={"page": 5}),
        Document(page_content="Content 2", metadata={"page": 7}),
        Document(page_content="Content 3", metadata={"page": 5}),  # Duplicate
    ]

    result = formatter.extract_page_numbers(docs)
    assert result == [5, 7]  # Should be sorted and unique


def test_create_snippet_citations():
    """Test creating citation objects with snippets"""
    formatter = CitationFormatter()

    docs = [
        Document(
            page_content="This is a long piece of content that should be truncated at 200 characters for the snippet display in the UI. "
            * 3,
            metadata={"page": 5},
        ),
    ]

    result = formatter.create_snippet_citations(docs)

    assert len(result) == 1
    assert result[0].page_number == 6  # 0-based to 1-based conversion
    assert len(result[0].snippet) == 200
    # Snippet is truncated to exactly 200 chars (doesn't automatically add "...")
