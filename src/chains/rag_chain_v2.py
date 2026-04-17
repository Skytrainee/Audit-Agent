from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from src.project_config import DEFAULT_LLM_MODEL


RAG_SYSTEM_PROMPT = """You are an audit-regulation QA assistant.
Answer strictly based on the retrieved context. Do not fabricate facts.

Requirements:
1. Respond in Chinese.
2. Start with a concise conclusion.
3. Then explain in bullet points.
4. Cite sources whenever possible using a format like: filename page X.
5. If the retrieved context is insufficient, say that the answer cannot be determined from the current evidence.
"""

RAG_HUMAN_PROMPT = """Question:
{question}

Retrieved context:
{context}
"""


@dataclass
class RetrievedSource:
    chunk_id: str
    source: str
    page: int
    score: float
    content: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "score": self.score,
            "content": self.content,
        }


class AuditRagChain:
    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.1,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self._chain = self._build_chain()

    def _build_chain(self):
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "LangChain dependencies are not installed. Please install langchain and langchain-openai."
            ) from exc

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_SYSTEM_PROMPT),
                ("human", RAG_HUMAN_PROMPT),
            ]
        )
        llm = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
        )
        return prompt | llm | StrOutputParser()

    def invoke(self, question: str, retrieved_sources: Iterable[RetrievedSource]) -> str:
        context = self._format_context(list(retrieved_sources))
        return self._chain.invoke(
            {
                "question": question,
                "context": context,
            }
        )

    @staticmethod
    def _format_context(retrieved_sources: List[RetrievedSource]) -> str:
        blocks = []
        for index, item in enumerate(retrieved_sources, start=1):
            blocks.append(
                "\n".join(
                    [
                        f"[{index}] source: {item.source} | page: {item.page}",
                        f"chunk_id: {item.chunk_id}",
                        f"score: {item.score:.4f}",
                        f"content: {item.content}",
                    ]
                )
            )
        return "\n\n".join(blocks)
