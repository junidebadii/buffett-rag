from langchain_core.documents import Document
from typing import List

from buffett_rag.data.models import Citation


class CitationFormatter:
    @staticmethod
    def format_citation(page_numbers: List[int]) -> str:
        """Format citations as (Buffett Letters, p. X) or (Buffett Letters, pp. X–Y)"""
        if not page_numbers:
            return ""

        # Convert 0-based to 1-based page numbers for display
        display_pages = [p + 1 for p in page_numbers]

        if len(display_pages) == 1:
            return f"(Buffett Letters, p. {display_pages[0]})"
        else:
            # Check if pages are consecutive
            is_consecutive = all(
                display_pages[i] + 1 == display_pages[i + 1]
                for i in range(len(display_pages) - 1)
            )

            if is_consecutive and len(display_pages) > 1:
                return f"(Buffett Letters, pp. {display_pages[0]}–{display_pages[-1]})"
            else:
                # Non-consecutive pages, list them individually
                page_list = ", ".join(map(str, display_pages))
                return f"(Buffett Letters, pp. {page_list})"

    @staticmethod
    def extract_page_numbers(documents: List[Document]) -> List[int]:
        """Extract page numbers from retrieved documents (0-based from LangChain)"""
        pages = []
        for doc in documents:
            if "page" in doc.metadata:
                pages.append(int(doc.metadata["page"]))
        return sorted(set(pages))  # Return sorted unique page numbers (0-based)

    @staticmethod
    def create_snippet_citations(documents: List[Document]) -> List[Citation]:
        """Create citation objects with page numbers and snippets"""
        citations = []
        for doc in documents:
            page_number = (
                doc.metadata.get("page", 0) + 1
            )  # Convert to 1-based for display
            snippet = doc.page_content[:200]
            citations.append(Citation(page_number=page_number, snippet=snippet))
        return citations
