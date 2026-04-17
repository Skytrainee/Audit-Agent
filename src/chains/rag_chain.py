from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from src.project_config import DEFAULT_LLM_MODEL


RAG_SYSTEM_PROMPT = """你是一名审计法规问答助手。
你必须严格基于给定的检索上下文回答问题，不要编造。

回答要求：
1. 先给结论。
2. 再分点说明。
3. 尽量引用来源，引用格式示例：文件名第X页。
4. 如果上下文不足以支持明确结论，请明确说明“根据当前检索内容，暂无法确定”。
"""

RAG_HUMAN_PROMPT = """问题：
{question}

检索上下文：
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
                        f"[{index}] 来源：{item.source} 第{item.page}页",
                        f"chunk_id: {item.chunk_id}",
                        f"相关度: {item.score:.4f}",
                        f"内容：{item.content}",
                    ]
                )
            )
        return "\n\n".join(blocks)
