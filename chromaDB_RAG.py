import os
from pathlib import Path
import torch
import chromadb
import streamlit as st
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 설정
# =========================
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = str(BASE_DIR / "mychroma")
COLLECTION_NAME = "HYWU-RuleDocuments"
TOP_K = 3
LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교 전공심화 모집요강 및 관련 안내 문서 기반 질의응답입니다. "
    "제공된 Context에 근거해서만 답하고, 근거에 없으면 '문서에서 확인되지 않습니다'라고 답하세요."
)

st.set_page_config(page_title="RAG 챗봇")
st.title("모집요강 RAG 챗봇 (ChromaDB + FactChat)")


@st.cache_resource
def load_embedder():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tokenizer, model


@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME)


def embed_text(text: str, tokenizer, model) -> list[float]:
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()


api_key = st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
base_url = (
    st.secrets.get("OPENAI_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or "https://factchat-cloud.mindlogic.ai/v1/gateway"
)

if not api_key:
    st.warning("OPENAI_API_KEY가 없습니다. .streamlit/secrets.toml 또는 Streamlit Cloud Secrets에 설정하세요.")
    st.stop()

tokenizer, embed_model = load_embedder()
collection = load_collection()
llm_client = OpenAI(api_key=api_key, base_url=base_url)

st.caption(f"컬렉션 `{COLLECTION_NAME}` 문서 수: {collection.count()}개")

question = st.text_input("질문을 입력하세요")

if question:
    q_emb = embed_text(question, tokenizer, embed_model)
    result = collection.query(
        query_embeddings=[q_emb],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    docs = result["documents"][0] if result.get("documents") else []
    metas = result["metadatas"][0] if result.get("metadatas") else []
    context = "\n\n".join(docs)

    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
        ],
        temperature=0,
    )

    st.subheader("답변")
    st.write(response.choices[0].message.content)

    with st.expander("검색된 근거 청크"):
        for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
            page = meta.get("page", "?") if isinstance(meta, dict) else "?"
            st.markdown(f"**[{i}] (p.{page})** {doc}")