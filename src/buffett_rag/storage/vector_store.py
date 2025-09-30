from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List, Optional

from buffett_rag.config.settings import Settings


class VectorStoreManager:
    def __init__(self, settings: Settings, embeddings):
        self.settings = settings
        self.embeddings = embeddings
        self.vector_store: Optional[FAISS] = None

    def create_or_load_index(self, documents: List[Document]) -> FAISS:
        """Create new FAISS index or load from cache"""
        # Check if actual FAISS index files exist (not just directory)
        index_faiss_file = self.settings.index_dir / "index.faiss"
        index_pkl_file = self.settings.index_dir / "index.pkl"

        if index_faiss_file.exists() and index_pkl_file.exists():
            self.vector_store = self.load_index()
        else:
            self.settings.index_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
            self.vector_store.save_local(str(self.settings.index_dir))
        return self.vector_store

    def save_index(self) -> None:
        """Persist FAISS index to .cache/index/"""
        if self.vector_store:
            self.vector_store.save_local(str(self.settings.index_dir))

    def load_index(self) -> FAISS:
        """Load FAISS index from .cache/index/"""
        return FAISS.load_local(
            str(self.settings.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
