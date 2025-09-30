from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class DocumentChunk:
    text: str
    page_number: int
    chunk_id: str
    metadata: Dict[str, Any]


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    similarity_score: float


@dataclass
class Citation:
    page_number: int
    snippet: str


@dataclass
class AnswerWithCitations:
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievalResult]
