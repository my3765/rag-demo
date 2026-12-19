"""
Streamlit HITL(Human-In-The-Loop) 간단 RAG

RAG 흐름과 화면 단계의 대응
  Query     (질문)        : STEP 1  질문 입력
  Retrieve  (검색)        : STEP 2  폴더 지정 → 목록 보기 → 파일 선택   <- 검색기(retriever) 역할을 '사람'이 수행
  Augment   (증강)        : STEP 3  선택한 파일 내용 확인·수정 + 질문과 결합해 최종 프롬프트 구성
  Approve   (HITL 승인)   : STEP 4  최종 프롬프트 확인 후 전송 승인
  Generate  (생성)        : STEP 5  LLM 호출 → 답변

실행:  streamlit run basic_RAG.py
설치:  pip install streamlit openai python-dotenv pypdf
"""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# =========================
# 설정
# =========================
TEXT_EXT = {".txt", ".md", ".csv", ".json", ".jsonl", ".py", ".log", ".html", ".xml", ".yaml", ".yml"}
ALL_EXT = TEXT_EXT | {".pdf"}          # pdf는 pypdf 필요
DEFAULT_SYSTEM = (
    "당신은 제공된 참고 문서를 근거로 답변하는 도우미입니다. "
    "문서에 없는 내용은 '문서에서 확인되지 않습니다'라고 답하고, 근거가 된 파일명을 함께 알려 주세요."
)

st.set_page_config(page_title="HITL RAG", page_icon="📂", layout="wide")
st.title("📂 HITL RAG : 질문 → 파일 선택 → 답변")
st.markdown(
    "**① Query**(질문) → **② Retrieve**(사람이 파일 선택) → **③ Augment**(내용 확인·프롬프트 결합) "
    "→ **④ Approve**(전송 승인) → **⑤ Generate**(답변)"
)
st.caption("일반 RAG는 벡터 검색기가 문서를 골라 주지만, 여기서는 사람(Human)이 그 역할을 맡고 최종 전송도 직접 승인합니다.")


# =========================
# 유틸 함수
# =========================
def list_files(folder: str, recursive: bool) -> list[str]:
    """폴더 안의 지원 확장자 파일을 폴더 기준 상대경로 목록으로 반환"""
    base = Path(folder).expanduser()
    it = base.rglob("*") if recursive else base.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in ALL_EXT]
    return sorted(str(p.relative_to(base)) for p in files)


def read_file(path: Path) -> str:
    """파일 내용을 텍스트로 읽기 (utf-8 -> cp949 순으로 시도, pdf는 pypdf)"""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return "[오류] PDF를 읽으려면 `pip install pypdf` 가 필요합니다."
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def doc_key(name: str) -> str:
    return f"doc::{name}"


# =========================
# 사이드바 : LLM 설정
# =========================
with st.sidebar:
    st.header(">>> LLM 설정 <<<")
    api_key = st.text_input("API Key", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
    base_url = st.text_input("Base URL (선택, OpenAI 호환 서버용)", value=os.environ.get("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway"))
    model = st.text_input("Model", value="gpt-5.5")
    temperature = st.slider("temperature", 0.0, 1.0, 0.0, 0.1)
    max_chars = st.number_input("파일당 최대 글자 수", min_value=500, max_value=200_000, value=20_000, step=500,
                                help="너무 길면 토큰 초과/비용 증가. 초과분은 잘립니다.")
    system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM, height=140)


# =========================
# STEP 1. Query : 질문 입력 (user prompt)
# =========================
st.header("STEP 1. 질문 입력 [Query]")
question = st.text_area(
    "질문 (user prompt)", key="question", height=100,
    placeholder="예: 휴학 신청 기한이 어떻게 되나요?   (입력 후 Ctrl+Enter 또는 입력창 밖을 클릭)",
)
if not question.strip():
    st.info("질문을 먼저 입력하세요. 질문을 입력하면 다음 단계(파일 선택)가 나타납니다.")
    st.stop()


# =========================
# STEP 2. Retrieve : 폴더 지정 → 목록 보기 → 파일 선택 (사람이 검색기 역할)
# =========================
st.header("STEP 2. 참고 파일 찾기 [Retrieve]")
st.caption("위 질문에 답하는 데 필요한 문서를 직접 골라 주세요.")

col1, col2, col3 = st.columns([6, 1.5, 1.5])
folder = col1.text_input("폴더 경로", value=st.session_state.get("folder", str(Path.cwd())),
                         placeholder=r"예: C:\Users\me\Documents\rules")
recursive = col2.checkbox("하위 폴더 포함", value=False)
col3.write("")  # 버튼 높이 맞춤
col3.write("")
if col3.button("*** 목록 보기", use_container_width=True):
    if not Path(folder).expanduser().is_dir():
        st.error("존재하지 않는 폴더입니다. 경로를 확인하세요.")
    else:
        st.session_state["folder"] = folder
        st.session_state["files"] = list_files(folder, recursive)
        # 이전 폴더에서 읽어둔 문서 캐시/선택/답변 초기화
        for k in [k for k in st.session_state if k.startswith("doc::")]:
            del st.session_state[k]
        st.session_state.pop("selected", None)
        st.session_state.pop("answer", None)

files = st.session_state.get("files")
if files is None:
    st.info("폴더 경로를 입력하고 **목록 보기**를 누르세요.")
    st.stop()
if not files:
    st.warning(f"지원 확장자({', '.join(sorted(ALL_EXT))}) 파일이 없습니다.")
    st.stop()

st.caption(f"📁 {st.session_state['folder']}  |  {len(files)}개 파일")
selected = st.multiselect("프롬프트에 포함할 파일 선택", options=files, key="selected")
if not selected:
    st.info("질문에 필요한 파일을 1개 이상 선택하세요.")
    st.stop()


# =========================
# STEP 3. Augment : 내용 확인·수정 → 질문과 결합
# =========================
st.header("STEP 3. 내용 확인·수정  [Augment]")
st.caption("선택한 파일의 내용입니다. 질문과 무관한 부분은 지우고 필요한 부분만 남기면 정확도가 올라가고 토큰도 절약됩니다.")

docs: dict[str, str] = {}
base = Path(st.session_state["folder"]).expanduser()
for name in selected:
    key = doc_key(name)
    if key not in st.session_state:                 # 처음 선택했을 때만 파일 읽기
        text = read_file(base / name)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[잘림]"
        st.session_state[key] = text
    with st.expander(f"📄 {name}  ({len(st.session_state[key]):,}자)", expanded=len(selected) == 1):
        st.text_area("내용", key=key, height=250, label_visibility="collapsed")
    docs[name] = st.session_state[key]

# 최종 프롬프트 구성 : system = 지침 + 참고문서(context) / user = 질문
context = "\n\n".join(f"### 파일: {n}\n{t}" for n, t in docs.items())
system_content = system_prompt + f"\n\n[참고 문서]\n{context}"
messages = [
    {"role": "system", "content": system_content},
    {"role": "user", "content": question},
]


# =========================
# STEP 4. Approve : 최종 프롬프트 확인 → 전송 승인 (HITL)
# =========================
st.header("STEP 4. 최종 프롬프트 확인·승인  [Approve]")
with st.expander("🔍 LLM에 전달될 최종 프롬프트 보기"):
    st.markdown("**system** (지침 + 참고 문서)")
    st.code(system_content, language="markdown")
    st.markdown("**user** (질문)")
    st.code(question, language="markdown")
st.caption(f"대략 {len(system_content) + len(question):,}자 (한글은 대략 1자 ≈ 1~2토큰)")

approved = st.checkbox("✅ 위 프롬프트 내용을 확인했고 전송을 승인합니다.")


# =========================
# STEP 5. Generate : LLM 호출
# =========================
st.header("STEP 5. 답변 생성  [Generate]")
if st.button("🚀 답변 생성", type="primary", disabled=not approved):
    if not api_key:
        st.error("API Key를 입력하세요.")
    else:
        try:
            client = OpenAI(api_key=api_key, base_url=base_url or None)
            with st.spinner("LLM 호출 중..."):
                resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
            st.session_state["answer"] = resp.choices[0].message.content
            u = resp.usage
            st.session_state["usage"] = f"input={u.prompt_tokens}, output={u.completion_tokens}, total={u.total_tokens}"
        except Exception as e:
            st.error(f"LLM 호출 실패: {e}")

if "answer" in st.session_state:
    st.subheader("💬 답변")
    st.markdown(st.session_state["answer"])
    st.caption(f"tokens: {st.session_state.get('usage', '')}")
