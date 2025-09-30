from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List

from buffett_rag.config.settings import Settings


class DocumentProcessor:
    def __init__(self, settings: Settings):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            add_start_index=True,
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents while preserving page number metadata"""
        # RecursiveCharacterTextSplitter preserves parent metadata (including "page")
        chunks = self.splitter.split_documents(documents)

        # Verify all chunks have page metadata (assertion for debugging)
        # assert all("page" in c.metadata for c in chunks), "Some chunks missing page metadata"

        return chunks
