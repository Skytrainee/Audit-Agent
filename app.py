from __future__ import annotations

import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HF_CACHE_BOOTSTRAP = PROJECT_ROOT / "outputs" / "huggingface_cache"
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HOME", str(HF_CACHE_BOOTSTRAP))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_BOOTSTRAP / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_BOOTSTRAP / "transformers"))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")

from src.project_config import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_FAISS_METADATA_PATH,
    DEFAULT_LLM_MODEL,
    DEFAULT_RAG_TOP_K,
    HF_CACHE_DIR,
)
from src.services.qa_service import AuditQaService


def get_default_model() -> str:
    return os.environ.get("OLLAMA_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_LLM_MODEL


def get_default_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""


def get_default_api_key() -> str:
    return os.environ.get("OLLAMA_API_KEY") or os.environ.get("OPENAI_API_KEY") or "ollama"


@st.cache_resource(show_spinner=False)
def build_service(model: str, api_key: str, base_url: str, top_k: int) -> AuditQaService:
    return AuditQaService(
        index_path=DEFAULT_FAISS_INDEX_PATH,
        metadata_path=DEFAULT_FAISS_METADATA_PATH,
        cache_dir=HF_CACHE_DIR,
        llm_model=model,
        api_key=api_key,
        base_url=base_url or None,
        top_k=top_k,
    )


st.set_page_config(page_title="Audit RAG QA", page_icon="R", layout="wide")

if "question_history" not in st.session_state:
    st.session_state.question_history = []

EXAMPLE_QUESTIONS = [
    "审计证据是指什么？",
    "审计人员应当具备哪些职业要求？",
    "审计人员判断重要性时，可以关注哪些因素？",
]

st.title("审计文档 RAG 问答")
st.caption("基于本地索引的法规检索与问答")

with st.sidebar:
    st.subheader("运行参数")
    top_k = st.slider("检索条数 Top-K", min_value=1, max_value=8, value=DEFAULT_RAG_TOP_K, step=1)
    model_name = st.text_input("LLM 模型", value=get_default_model())
    base_url = st.text_input("Base URL", value=get_default_base_url(), placeholder="http://localhost:11434/v1")
    api_key = st.text_input("API Key", value=get_default_api_key(), type="password")
    st.caption(f"索引文件：{DEFAULT_FAISS_INDEX_PATH}")

question = st.text_area(
    "请输入问题",
    height=120,
    placeholder="例如：审计机关进行专项审计调查时是否适用本准则？",
)

example_cols = st.columns(len(EXAMPLE_QUESTIONS))
for index, sample_question in enumerate(EXAMPLE_QUESTIONS):
    if example_cols[index].button(f"示例问题 {index + 1}", use_container_width=True):
        st.session_state["example_question"] = sample_question

if st.session_state.get("example_question"):
    question = st.session_state["example_question"]
    st.text_area(
        "当前示例问题",
        value=question,
        height=120,
        disabled=True,
        key="example_preview",
    )

ask_button = st.button("开始问答", type="primary", use_container_width=True)

if ask_button:
    if not question.strip():
        st.warning("请先输入问题。")
    else:
        try:
            service = build_service(
                model=model_name.strip(),
                api_key=api_key.strip(),
                base_url=base_url.strip(),
                top_k=top_k,
            )
            with st.spinner("正在检索并生成回答..."):
                response = service.ask(question.strip(), top_k=top_k)

            st.session_state.question_history.insert(
                0,
                {
                    "question": question.strip(),
                    "answer": response.answer,
                },
            )
            st.session_state.question_history = st.session_state.question_history[:5]

            st.subheader("回答")
            st.write(response.answer)

            st.subheader("引用来源")
            for item in response.retrieved_sources:
                st.markdown(
                    f"- `{item['source']}` 第 {item['page']} 页 | `score={item['score']:.4f}` | `{item['chunk_id']}`"
                )

            st.subheader("检索到的 Top-K 文本片段")
            for index, item in enumerate(response.retrieved_sources, start=1):
                with st.expander(f"片段 {index} | {item['source']} | 第 {item['page']} 页", expanded=index == 1):
                    st.code(item["content"], language="text")
        except Exception as exc:
            st.error(f"运行失败：{exc}")

if st.session_state.question_history:
    st.subheader("最近问答历史")
    for index, item in enumerate(st.session_state.question_history, start=1):
        with st.expander(f"历史 {index}：{item['question']}", expanded=index == 1):
            st.markdown("**问题**")
            st.write(item["question"])
            st.markdown("**回答**")
            st.write(item["answer"])
