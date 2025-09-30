from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.documents import Document
from typing import List

from buffett_rag.config.settings import Settings


class AnswerGenerator:
    def __init__(self, settings: Settings):
        self.llm = ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=settings.temperature,
            api_key=settings.openai_api_key,
        )

    def generate_answer(self, query: str, context_docs: List[Document]) -> str:
        """Generate answer with inline citations using LangChain chat model"""
        messages = self._create_prompt(query, context_docs)
        response = self.llm.invoke(messages)
        answer = str(response.content) if response.content else ""

        # Post-check: ensure citations are present, add fallback if needed
        import re

        if not re.search(r"\(Buffett Letters, p\. \d+\)", answer):
            # Add fallback sources line
            pages = [doc.metadata.get("page", "Unknown") for doc in context_docs]
            unique_pages = sorted(set(p for p in pages if p != "Unknown"))
            if unique_pages:
                # Convert to 1-based for display
                display_pages = [p + 1 for p in unique_pages]
                sources_line = f"\n\nSources: Buffett Letters, pp. {', '.join(map(str, display_pages))}"
                answer += sources_line

        return answer

    def _create_prompt(
        self, query: str, context_docs: List[Document]
    ) -> List[BaseMessage]:
        """Create system and human messages for citation-aware answering"""
        system_msg = SystemMessage(
            content="""
        You are an expert on Warren Buffett's Partnership Letters. Answer questions using ONLY the provided context.
        
        CRITICAL REQUIREMENTS:
        1. Include inline citations in the format (Buffett Letters, p. X) wherever you reference specific information
        2. If information spans multiple pages, use (Buffett Letters, pp. X-Y)  
        3. If you cannot answer based solely on the provided context, say "I cannot answer this based on the available letters."
        4. Every factual claim must have a citation
        5. Convert page numbers from 0-based to 1-based for display (add 1 to page numbers from metadata)
        
        Context documents:
        """
            + "\n".join(
                [
                    f"Page {doc.metadata.get('page', '?') + 1 if doc.metadata.get('page') != '?' else '?'}: {doc.page_content}"
                    for doc in context_docs
                ]
            )
        )

        human_msg = HumanMessage(content=f"Question: {query}")
        return [system_msg, human_msg]
