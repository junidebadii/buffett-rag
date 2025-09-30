from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from typing import List
import requests
from pathlib import Path

from buffett_rag.config.settings import Settings


class BuffettLettersLoader:
    def __init__(self, settings: Settings):
        self.settings = settings

    def download_pdf(self) -> Path:
        """Download PDF if not exists, return path"""
        pdf_path = self.settings.docs_dir / "buffett_partnership_letters.pdf"

        if not pdf_path.exists():
            self.settings.docs_dir.mkdir(parents=True, exist_ok=True)

            response = requests.get(self.settings.doc_url, timeout=30)
            response.raise_for_status()

            with open(pdf_path, "wb") as f:
                f.write(response.content)

        return pdf_path

    def load_documents(self) -> List[Document]:
        """Load PDF using LangChain PyPDFLoader with page metadata"""
        pdf_path = self.download_pdf()
        loader = PyPDFLoader(str(pdf_path))
        return loader.load()
