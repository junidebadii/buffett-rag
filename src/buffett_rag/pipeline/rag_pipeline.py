from typing import Optional, Any
from langchain_community.vectorstores import FAISS

from buffett_rag.config.settings import Settings
from buffett_rag.data.loader import BuffettLettersLoader
from buffett_rag.data.processor import DocumentProcessor
from buffett_rag.data.models import AnswerWithCitations, RetrievalResult, DocumentChunk
from buffett_rag.embeddings.langchain_embedder import EmbeddingsManager
from buffett_rag.storage.vector_store import VectorStoreManager
from buffett_rag.retrieval.citations import CitationFormatter
from buffett_rag.generation.llm import AnswerGenerator


class RAGPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.loader = BuffettLettersLoader(settings)
        self.processor = DocumentProcessor(settings)
        self.embeddings = EmbeddingsManager(settings).embeddings
        self.vector_store_manager = VectorStoreManager(settings, self.embeddings)
        self.vector_store: Optional[FAISS] = None
        self.retriever: Any = None
        self.answer_generator = AnswerGenerator(settings)
        self.citation_formatter = CitationFormatter()

    def build_index(self) -> None:
        """Build or load FAISS index - deterministic pipeline: load → chunk → embed → FAISS"""
        pdfs = self.loader.load_documents()
        chunks = self.processor.chunk_documents(pdfs)
        self.vector_store = self.vector_store_manager.create_or_load_index(chunks)
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.settings.top_k}
        )

    def query(self, question: str) -> AnswerWithCitations:
        """Main query pipeline: retrieve → generate with citations"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Run build_index() first.")

        # Use similarity_search_with_score for better retrieval with scores
        docs_with_scores = self.vector_store.similarity_search_with_score(
            question, k=self.settings.top_k
        )
        docs = [doc for doc, score in docs_with_scores]

        answer = self.answer_generator.generate_answer(question, docs)

        # Build citations and retrieved chunks from docs with scores
        citations = self.citation_formatter.create_snippet_citations(docs)
        retrieved_chunks = [
            RetrievalResult(
                chunk=DocumentChunk(
                    text=doc.page_content,
                    page_number=doc.metadata.get("page", 0)
                    + 1,  # Convert to 1-based for display
                    chunk_id=f"chunk_{i}",
                    metadata=doc.metadata,
                ),
                similarity_score=score,
            )
            for i, (doc, score) in enumerate(docs_with_scores)
        ]

        return AnswerWithCitations(
            answer=answer, citations=citations, retrieved_chunks=retrieved_chunks
        )
