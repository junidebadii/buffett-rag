from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List

from buffett_rag.config.settings import Settings


class DocumentRetriever:
    def __init__(self, vector_store: FAISS, settings: Settings):
        self.retriever = vector_store.as_retriever(search_kwargs={"k": settings.top_k})

    def retrieve(self, query: str) -> List[Document]:
        """Retrieve relevant documents"""
        return self.retriever.get_relevant_documents(query)
