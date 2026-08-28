# -*- coding: utf-8 -*-
"""
엑셀 파일 기반 RAG 챗봇 (CSV 로더 + FAISS 벡터 DB)

- OpenAI API (모델: gpt-4o-mini) 사용
- 엑셀(.xlsx) → CSV 변환 후 CSVLoader 로 문서 로드
- FAISS 벡터 DB 구축
- 답변과 함께 '검색된 문서(출처)' 를 확인 가능
- OpenAI API Key 를 웹페이지에서 입력
"""

import os
import io
import glob
import json
import uuid
import warnings
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

# FAISS/LangChain 의 무해한 경고(관련도 점수 범위·L2 정규화)를 로그에서 숨김
warnings.filterwarnings("ignore", message="Relevance scores must be between 0 and 1")
warnings.filterwarnings("ignore", message="Normalizing L2 is not applicable.*")

from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# --------------------------------------------------------------------------- #
# 기본 설정
# --------------------------------------------------------------------------- #
MODEL_NAME = "gpt-4o-mini"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RULES_FILE = os.path.join(DATA_DIR, "business_rules.json")
PENDING_FILE = os.path.join(DATA_DIR, "qa_pending.json")   # 검수 대기 질의응답
LEARNED_FILE = os.path.join(DATA_DIR, "qa_learned.json")   # 승인된 학습 질의응답
STATS_FILE = os.path.join(DATA_DIR, "qa_stats.json")       # 질문 빈도 통계


# --------------------------------------------------------------------------- #
# 업무 용어 규칙 (동의어/처리기준) 로드·저장
#   벡터검색이 못 잡는 회사 고유 규칙(예: 택배=우편료)을 보정한다.
# --------------------------------------------------------------------------- #
def load_rules():
    try:
        with open(RULES_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_rules(rules):
    with open(RULES_FILE, "w", encoding="utf-8") as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)


def match_rules(question, rules):
    """질문에 포함된 키워드로 해당되는 규칙을 찾는다."""
    hits = []
    for r in rules:
        if any(kw and kw in question for kw in r.get("keywords", [])):
            hits.append(r)
    return hits


# --------------------------------------------------------------------------- #
# 질의 학습 (관리자 검수 후 지식화)
#   - 모든 질의응답을 검수 대기 목록(PENDING)에 기록
#   - 관리자가 승인하면 LEARNED 로 이동 + 벡터 DB 에 지식으로 추가
#   - 이후 비슷한 질문 시 '학습된 Q&A' 로 검색·참고됨
# --------------------------------------------------------------------------- #
def _load_json_list(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_json_list(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def log_pending_qa(question, answer, mode):
    """질의응답을 검수 대기 목록에 추가 (최근 100건 유지)."""
    items = _load_json_list(PENDING_FILE)
    items.append(
        {
            "id": uuid.uuid4().hex[:8],
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "mode": mode,
            "question": question,
            "answer": answer,
        }
    )
    _save_json_list(PENDING_FILE, items[-100:])


def qa_to_document(it):
    """학습 Q&A 항목을 검색용 Document 로 변환."""
    content = (
        f"[학습된 Q&A]\n질문: {it.get('question', '')}\n"
        f"답변: {it.get('answer', '')}"
    )
    return Document(
        page_content=content,
        metadata={"source": "학습된 Q&A", "row": it.get("ts", "")},
    )


def add_learned_to_store(vs, items=None):
    """승인된 학습 Q&A 를 벡터 스토어에 문서로 추가."""
    if vs is None:
        return
    items = items if items is not None else _load_json_list(LEARNED_FILE)
    docs = [qa_to_document(it) for it in items]
    if docs:
        try:
            vs.add_documents(docs)
        except Exception:
            pass


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def bump_query_stat(question):
    """질문 빈도를 집계 (예시 질문 자동 노출용)."""
    key = " ".join(question.strip().split())
    if not key:
        return
    stats = _load_json(STATS_FILE, {})
    e = stats.get(key, {"question": question.strip(), "count": 0})
    e["count"] = int(e.get("count", 0)) + 1
    e["question"] = question.strip()
    e["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    stats[key] = e
    _save_json_list(STATS_FILE, stats)


def get_top_questions(default_examples, n=4):
    """자주 묻는 질문(2회 이상)을 우선 반환하고, 부족하면 기본 예시로 채운다.

    반환: [(질문, 빈도), ...]  (빈도>1 일 때만 배지 표시용)
    """
    stats = _load_json(STATS_FILE, {})
    frequent = sorted(
        [e for e in stats.values() if int(e.get("count", 0)) >= 2],
        key=lambda e: e.get("count", 0),
        reverse=True,
    )
    result = [(e["question"], int(e["count"])) for e in frequent[:n]]
    seen = {q for q, _ in result}
    for q in default_examples:
        if len(result) >= n:
            break
        if q not in seen:
            result.append((q, 1))
            seen.add(q)
    return result[:n]


# --------------------------------------------------------------------------- #
# 관리자/사용자 모드 · 인덱스 디스크 저장 · API 키 해석
# --------------------------------------------------------------------------- #
INDEX_DIR = os.path.join(DATA_DIR, "faiss_index")
INDEX_BLOB = os.path.join(INDEX_DIR, "store.pkl")
INDEX_META = os.path.join(INDEX_DIR, "meta.json")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")  # 업로드 파일 영구 보관
# 관리자 진입 코드: 환경변수 ADMIN_CODE 로 바꿀 수 있음 (기본 "1")
ADMIN_CODE = os.environ.get("ADMIN_CODE", "1")


def load_uploaded_store():
    """디스크(uploads/)에 보관된 업로드 파일들을 {파일명: bytes} 로 읽는다."""
    store = {}
    if os.path.isdir(UPLOADS_DIR):
        for fn in sorted(os.listdir(UPLOADS_DIR)):
            fp = os.path.join(UPLOADS_DIR, fn)
            if os.path.isfile(fp):
                try:
                    with open(fp, "rb") as f:
                        store[fn] = f.read()
                except Exception:
                    pass
    return store


def save_uploaded_file(name, data):
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    with open(os.path.join(UPLOADS_DIR, name), "wb") as f:
        f.write(data)


def delete_uploaded_file(name):
    try:
        os.remove(os.path.join(UPLOADS_DIR, name))
    except Exception:
        pass


@st.cache_resource
def _key_store():
    """서버 프로세스 전체가 공유하는 키 저장소 (세션 간 공유, 디스크 미저장)."""
    return {"key": ""}


def set_shared_key(k):
    if k:
        _key_store()["key"] = k


def get_shared_key():
    try:
        return _key_store().get("key", "")
    except Exception:
        return ""


def resolve_api_key(entered=""):
    """입력 > 서버 공유 키 > 환경변수 OPENAI_API_KEY > secrets 순으로 찾는다.

    관리자가 사이드바에 한 번 입력하면 서버 메모리에 공유되어,
    일반 사용자 세션에서도 키 입력 없이 사용할 수 있다.
    """
    if entered:
        return entered
    shared = get_shared_key()
    if shared:
        return shared
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return ""


def save_index(vs, n_files, n_docs):
    """구축한 FAISS 인덱스를 디스크에 저장해 모든 세션이 공유하게 한다.

    faiss.write_index 는 Windows 에서 한글 경로를 못 여는 버그가 있으므로,
    바이트로 직렬화한 뒤 Python 파일 IO(유니코드 경로 정상 처리)로 저장한다.
    """
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(INDEX_BLOB, "wb") as f:
        f.write(vs.serialize_to_bytes())
    with open(INDEX_META, "w", encoding="utf-8") as f:
        json.dump({"files": n_files, "docs": n_docs}, f)


def load_index(api_key):
    """디스크에 저장된 FAISS 인덱스를 불러온다 (없거나 실패하면 (None, None))."""
    if not os.path.isfile(INDEX_BLOB) or not api_key:
        return None, None
    try:
        emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
        with open(INDEX_BLOB, "rb") as f:
            data = f.read()
        # 구축 시와 동일한 코사인 설정으로 복원 (관련도 점수 일관성)
        vs = FAISS.deserialize_from_bytes(
            serialized=data,
            embeddings=emb,
            distance_strategy=DistanceStrategy.COSINE,
            allow_dangerous_deserialization=True,
        )
        try:
            with open(INDEX_META, encoding="utf-8") as f:
                m = json.load(f)
            info = (m.get("files", 0), m.get("docs", 0))
        except Exception:
            info = (0, vs.index.ntotal)
        return vs, info
    except Exception:
        return None, None


st.set_page_config(
    page_title="한솔제지 비용계정과목 안내 가이드", page_icon="📗", layout="wide"
)

# --------------------------------------------------------------------------- #
# 테마 : 한솔 코퍼레이트 스타일 (밝은 대시보드 · 인디고/그린 액센트)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    /* 시스템 한글 폰트 사용(웹폰트 다운로드 없음) → 초기 로딩 지연 제거 */
    :root {
      --hs-bg: #F0F2F5; --hs-card: #FFFFFF; --hs-primary: #4B3FB5;
      --hs-primary-dim: #3B3196; --hs-green: #37B24D; --hs-blue: #3B4CCA;
      --hs-text: #2D3748; --hs-text2: #718096; --hs-border: #E2E6EE;
    }

    .stApp, [data-testid="stAppViewContainer"] { background: var(--hs-bg); }
    html, body, .stApp, [class*="css"] {
      font-family: 'Malgun Gothic','Apple SD Gothic Neo','Segoe UI',sans-serif;
      color: var(--hs-text);
    }
    h1, h2, h3, h4 { color: var(--hs-text); font-weight: 700; }

    /* 한솔 코퍼레이트 헤더 밴드 */
    .hs-header {
      background: linear-gradient(135deg, #4B3FB5 0%, #6E5FD0 55%, #9C90E6 100%);
      border-radius: 14px; padding: 20px 24px; margin: 0 0 14px 0;
      display: flex; align-items: center; gap: 14px;
      box-shadow: 0 6px 18px rgba(75,63,181,0.22);
    }
    .hs-mark {
      width: 34px; height: 34px; border-radius: 8px;
      background: #FFFFFF; box-shadow: 0 2px 6px rgba(0,0,0,0.18);
      display: flex; align-items: center; justify-content: center;
      font-size: 18px; flex: none;
    }
    .hs-title { color: #fff; font-size: 26px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; }
    .hs-sub { color: rgba(255,255,255,0.88); font-size: 13px; margin-top: 3px; }
    .hs-badge {
      display: inline-block; margin-left: 8px; padding: 1px 8px; border-radius: 9999px;
      background: rgba(255,255,255,0.22); font-size: 11px; font-weight: 600;
    }

    /* 사이드바 : 화이트 + 우측 보더 */
    [data-testid="stSidebar"] { background: var(--hs-card); border-right: 1px solid var(--hs-border); }

    /* 카드형 : 채팅 메시지 · 확장 패널 */
    [data-testid="stChatMessage"] {
      background: var(--hs-card); border: 1px solid var(--hs-border);
      border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    [data-testid="stExpander"] details {
      background: var(--hs-card); border: 1px solid var(--hs-border) !important; border-radius: 12px !important;
    }

    /* 입력 : 화이트 + 보더 */
    [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"] {
      background: var(--hs-card) !important; border: 1px solid var(--hs-border) !important; border-radius: 10px !important;
    }
    [data-testid="stChatInput"] {
      background: var(--hs-card) !important; border: 1px solid var(--hs-border) !important; border-radius: 12px !important;
    }

    /* 버튼 : primary = 인디고, secondary = 화이트+보더 */
    .stButton > button {
      border-radius: 10px !important; font-weight: 600 !important;
      background: var(--hs-card); color: var(--hs-text); border: 1px solid var(--hs-border);
      transition: all .15s ease;
    }
    .stButton > button:hover { border-color: var(--hs-primary); color: var(--hs-primary); }
    .stButton > button[kind="primary"] {
      background: var(--hs-primary) !important; color: #fff !important; border: none !important;
      box-shadow: 0 2px 6px rgba(75,63,181,0.25);
    }
    .stButton > button[kind="primary"]:hover { background: var(--hs-primary-dim) !important; }

    /* 지표(metric) 카드 */
    [data-testid="stMetric"] {
      background: var(--hs-card); border: 1px solid var(--hs-border);
      border-radius: 12px; padding: 12px 14px;
    }
    [data-testid="stMetricValue"] {
      color: var(--hs-primary) !important; font-weight: 700;
      font-size: 1.15rem !important; line-height: 1.3 !important;
    }
    [data-testid="stMetricValue"] > div { font-size: 1.15rem !important; }
    [data-testid="stMetricLabel"] { color: var(--hs-text2) !important; }
    [data-testid="stMetricLabel"] p { font-size: 0.8rem !important; }
    [data-testid="stCaptionContainer"] { color: var(--hs-text2) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# 관리자/사용자 모드 판별 (URL 파라미터 ?admin=코드)
# --------------------------------------------------------------------------- #
try:
    _admin_param = st.query_params.get("admin", "")
except Exception:
    _admin_param = ""
IS_ADMIN = _admin_param == ADMIN_CODE

# 한솔 코퍼레이트 헤더
_badge = '<span class="hs-badge">🔐 관리자</span>' if IS_ADMIN else ""
st.markdown(
    f"""
    <div class="hs-header">
      <div class="hs-mark">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none"
             stroke="#4B3FB5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>
          <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>
        </svg>
      </div>
      <div>
        <div class="hs-title">한솔제지 비용계정과목 안내 가이드{_badge}</div>
        <div class="hs-sub">엑셀 데이터 기반 검색 답변 · 모델 {MODEL_NAME}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 일반 사용자 화면에서는 사이드바(설정)를 완전히 숨긴다.
if not IS_ADMIN:
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] {display: none !important;}
        [data-testid="collapsedControl"] {display: none !important;}
        [data-testid="stSidebarCollapsedControl"] {display: none !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# 세션 상태 초기화 (사이드바 상태 표시보다 먼저 실행되어야 함)
# --------------------------------------------------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "indexed_info" not in st.session_state:
    st.session_state.indexed_info = None   # (파일 수, 문서 수)
if "uploaded_store" not in st.session_state:
    # 디스크(uploads/)에 보관된 파일을 불러와 새로고침 후에도 유지
    st.session_state.uploaded_store = load_uploaded_store()

# 디스크에 저장된 인덱스 자동 로드 (관리자가 구축해두면 모든 사용자가 공유)
if st.session_state.vectorstore is None:
    _boot_key = resolve_api_key(st.session_state.get("admin_api_key", ""))
    if _boot_key:
        _vs, _info = load_index(_boot_key)
        if _vs is not None:
            st.session_state.vectorstore = _vs
            st.session_state.indexed_info = _info


# --------------------------------------------------------------------------- #
# 사이드바 : 상태 · API Key · 데이터 · 검색옵션 · 규칙
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### ⚙️ 설정")

    # --- 상태 요약 ---
    ready = st.session_state.vectorstore is not None
    docs_n = st.session_state.indexed_info[1] if st.session_state.indexed_info else 0
    c1, c2 = st.columns(2)
    c1.metric("상태", "준비됨 ✅" if ready else "미구축")
    c2.metric("인덱싱 문서", f"{docs_n:,}")

    # --- API Key ---
    # 새로고침(새 세션) 후에도 서버 메모리에 보관된 키로 입력창을 채워 고정
    if not st.session_state.get("admin_api_key"):
        _shared = get_shared_key()
        if _shared:
            st.session_state["admin_api_key"] = _shared
    entered_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        key="admin_api_key",
        help="관리자가 한 번 입력하면 서버 메모리에 공유되어, 새로고침 후에도 "
        "유지되고 일반 사용자도 키 입력 없이 사용할 수 있습니다. (디스크에는 "
        "저장되지 않으며 서버 재시작 시 초기화됩니다.)",
    )
    set_shared_key(entered_key)  # 서버 전체에 공유 → 사용자 세션도 사용 가능
    api_key = resolve_api_key(entered_key)

    # --- 데이터 소스 (미구축이면 자동으로 펼침) ---
    with st.expander("📁 데이터 소스", expanded=not ready):
        xlsx_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.xlsx")))
        # Excel 이 열려 있을 때 생기는 '~$' 잠금/임시 파일은 제외
        xlsx_names = [
            os.path.basename(f)
            for f in xlsx_files
            if not os.path.basename(f).startswith("~$")
        ]
        # key 를 주어 선택이 재실행에도 유지되게 하고, 기본은 '미선택'.
        # (폴더의 샘플 파일이 매번 자동 선택되는 문제 방지)
        selected_names = st.multiselect(
            "폴더의 엑셀 파일 (선택)",
            options=xlsx_names,
            default=[],
            key="selected_files",
            help="이 폴더에 있는 파일 목록입니다. 필요한 것만 고르세요. "
            "(직접 올린 파일은 아래 업로드를 사용하세요.)",
        )
        # 업로드 위젯. 업로드되는 즉시 파일 '내용'을 세션 + 디스크에 저장해
        # 재실행·새로고침 후에도 유지한다.
        new_uploads = st.file_uploader(
            "내 파일 업로드",
            type=["xlsx"],
            accept_multiple_files=True,
            key="uploaded_files",
        )
        for uf in new_uploads or []:
            data = uf.getvalue()
            st.session_state.uploaded_store[uf.name] = data
            save_uploaded_file(uf.name, data)  # 디스크에도 저장

        # 보관된 업로드 파일 목록 + 개별 삭제
        if st.session_state.uploaded_store:
            st.caption("**업로드된 파일** (새로고침 후에도 유지)")
            for fname in list(st.session_state.uploaded_store.keys()):
                uc = st.columns([0.85, 0.15])
                uc[0].markdown(f"- {fname}")
                if uc[1].button("🗑", key=f"del_up_{fname}", help="이 업로드 삭제"):
                    st.session_state.uploaded_store.pop(fname, None)
                    delete_uploaded_file(fname)  # 디스크에서도 삭제
                    st.rerun()

        # 이번 구축에 실제로 사용할 파일 미리보기
        will_use = list(selected_names) + list(st.session_state.uploaded_store.keys())
        if will_use:
            st.caption("**이번에 학습할 파일:** " + ", ".join(will_use))
        else:
            st.caption("학습할 파일을 선택하거나 업로드하세요.")

        build = st.button(
            "🔨 벡터 DB 구축 / 갱신", type="primary", use_container_width=True
        )

    # --- 검색 옵션 ---
    with st.expander("🔧 검색 옵션"):
        top_k = st.slider("출처로 표시할 최대 개수", 1, 10, 5)
        min_score = st.slider(
            "출처 표시 최소 관련도 (상대)",
            0.0,
            1.0,
            0.1,
            0.05,
            help="검색 결과 내에서 0~1 로 정규화한 상대 관련도 기준입니다. "
            "가장 관련도 높은 문서가 1.0. 0 으로 두면 상위 문서를 모두 표시합니다. "
            "(답변 생성에는 더 많은 문서를 참고하므로 이 값과 무관)",
        )

    # --- 업무 용어 규칙 (택배=우편료 처럼 벡터검색이 못 잡는 규칙 보정) ---
    rules = load_rules()
    with st.expander(f"📚 업무 용어 규칙 ({len(rules)})"):
        if rules:
            for idx, r in enumerate(rules):
                kws = ", ".join(r.get("keywords", []))
                cols = st.columns([0.85, 0.15])
                cols[0].markdown(f"- **{kws}** → {r.get('rule', '')}")
                if cols[1].button("🗑", key=f"del_rule_{idx}", help="이 규칙 삭제"):
                    rules.pop(idx)
                    save_rules(rules)
                    st.rerun()
        else:
            st.caption("등록된 규칙이 없습니다.")

        st.markdown("**➕ 규칙 추가**")
        new_kw = st.text_input("질문에 나오는 말 (쉼표)", placeholder="택배, 퀵서비스")
        new_terms = st.text_input("실제 용어 (쉼표)", placeholder="우편료, 통신비")
        new_rule = st.text_area(
            "처리 기준", placeholder="택배 비용은 통신비의 우편료로 처리한다."
        )
        if st.button("규칙 저장", use_container_width=True):
            kws = [w.strip() for w in new_kw.split(",") if w.strip()]
            terms = [w.strip() for w in new_terms.split(",") if w.strip()]
            if kws and (terms or new_rule.strip()):
                rules.append(
                    {
                        "keywords": kws,
                        "answer_terms": terms,
                        "rule": new_rule.strip()
                        or f"{', '.join(kws)} 은(는) {', '.join(terms)} 로 처리한다.",
                    }
                )
                save_rules(rules)
                st.success("규칙을 저장했습니다.")
                st.rerun()
            else:
                st.warning("키워드와, 용어 또는 설명을 입력하세요.")

    # --- 질의 학습 (관리자 검수) ---
    pending = _load_json_list(PENDING_FILE)
    learned = _load_json_list(LEARNED_FILE)
    with st.expander(f"🧠 질의 학습 ({len(pending)} 대기 · {len(learned)} 학습됨)"):
        st.caption(
            "사용자·관리자의 질의응답을 검수해 지식으로 추가합니다. "
            "학습하면 이후 비슷한 질문에서 참고됩니다."
        )
        if not pending:
            st.caption("검수할 질의가 없습니다.")
        for it in reversed(pending[-20:]):  # 최근 20건 표시
            st.markdown(f"**Q. {it['question']}**")
            st.caption(f"_{it['ts']} · {it['mode']}_")
            ans = it.get("answer", "")
            st.caption(ans[:160] + ("…" if len(ans) > 160 else ""))
            bc = st.columns(2)
            if bc[0].button("✅ 학습", key=f"appr_{it['id']}", help="지식으로 추가"):
                learned.append(
                    {
                        "id": it["id"],
                        "ts": it["ts"],
                        "question": it["question"],
                        "answer": it["answer"],
                    }
                )
                _save_json_list(LEARNED_FILE, learned)
                # 라이브 벡터스토어에 즉시 반영 + 디스크 저장
                if st.session_state.vectorstore is not None:
                    add_learned_to_store(st.session_state.vectorstore, [it])
                    info = st.session_state.indexed_info or (0, 0)
                    try:
                        save_index(st.session_state.vectorstore, info[0], info[1])
                    except Exception:
                        pass
                _save_json_list(
                    PENDING_FILE,
                    [p for p in pending if p["id"] != it["id"]],
                )
                st.rerun()
            if bc[1].button("🗑 삭제", key=f"ign_{it['id']}", help="학습하지 않고 제거"):
                _save_json_list(
                    PENDING_FILE,
                    [p for p in pending if p["id"] != it["id"]],
                )
                st.rerun()

    st.divider()
    if st.button("🆕 새 대화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# 유틸 : 다양한 표 파일 형식을 안전하게 DataFrame 으로 읽기
# --------------------------------------------------------------------------- #
def read_table_any(source, name: str) -> pd.DataFrame:
    """확장자를 믿지 않고 실제 바이트를 확인해 올바른 리더로 읽는다.

    지원: 진짜 xlsx(zip) / 구형 xls(OLE2) / HTML 표(ERP export) / CSV·TSV.
    확장자가 .xlsx 여도 내용이 다르면(예: File is not a zip file) 자동 대응.
    """
    if hasattr(source, "getvalue"):        # BytesIO (업로드)
        data = source.getvalue()
    elif hasattr(source, "read"):
        data = source.read()
    else:                                   # 경로 문자열
        with open(source, "rb") as fh:
            data = fh.read()

    # 0) DRM 암호화 문서 감지 (Fasoo 등) — 라이브러리로 복호화 불가
    drm_probe = data[:256]
    if b"DRM" in drm_probe or b"Fasoo" in drm_probe or b"encrypted" in drm_probe:
        raise ValueError(
            f"'{name}' 은(는) DRM(문서보안)으로 암호화된 파일입니다. "
            "엑셀에서 연 뒤 '다른 이름으로 저장'으로 DRM 을 해제한 사본을 "
            "만들어 업로드하세요. (사내 DRM 해제 절차 필요)"
        )

    head = data[:8]
    bio = io.BytesIO(data)

    # 1) 진짜 xlsx (ZIP 시그니처 PK\x03\x04)
    if head[:4] == b"PK\x03\x04":
        return pd.read_excel(bio, engine="openpyxl")

    # 2) 구형 xls (OLE2 복합문서 시그니처)
    if head == b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1":
        return pd.read_excel(bio, engine="xlrd")

    # 3) HTML/XML 표로 저장된 유사 엑셀 (회계/ERP export 에서 흔함)
    sniff = data[:2048].lstrip().lower()
    if (
        sniff.startswith(b"<")
        or b"<table" in sniff
        or b"<html" in sniff
        or b"spreadsheet" in sniff
    ):
        tables = pd.read_html(io.BytesIO(data))
        if tables:
            return tables[0]

    # 4) CSV / TSV (구분자 자동 추정)
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        for sep in (",", "\t", ";"):
            try:
                df = pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc)
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass

    raise ValueError(
        f"지원하지 않는 파일 형식이거나 파일이 손상되었습니다: {name}"
    )


# --------------------------------------------------------------------------- #
# 유틸 : 표 파일 → CSV 변환 후 CSVLoader 로 문서 로드
# --------------------------------------------------------------------------- #
def excel_to_documents(xlsx_source, source_name: str):
    """표 파일(경로/버퍼)을 CSV 로 변환 후 CSVLoader Document 리스트 반환."""
    df = read_table_any(xlsx_source, source_name)

    # 임시 CSV 파일 생성 (utf-8-sig: 한글 깨짐 방지)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8-sig", newline=""
    )
    df.to_csv(tmp.name, index=False)
    tmp.close()

    loader = CSVLoader(file_path=tmp.name, encoding="utf-8-sig")
    docs = loader.load()

    # 출처(파일명) 및 행 번호 메타데이터 부여
    for i, d in enumerate(docs):
        d.metadata["source"] = source_name
        d.metadata["row"] = i + 1

    os.unlink(tmp.name)
    return docs


@st.cache_resource(show_spinner=False)
def build_vectorstore(file_signature: tuple, _paths: list, _key: str):
    """FAISS 벡터 DB 구축. file_signature 가 바뀌면 재구축된다."""
    all_docs = []
    failed = []
    for source, name in _paths:
        try:
            all_docs.extend(excel_to_documents(source, name))
        except Exception as e:  # 한 파일이 깨져도 전체 구축은 계속
            failed.append((name, f"{type(e).__name__}: {e}"))

    if not all_docs:
        raise RuntimeError(
            "읽을 수 있는 엑셀 데이터가 없습니다. 실패 목록: "
            + ("; ".join(f"{n} ({m})" for n, m in failed) or "없음")
        )

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=_key)
    # 코사인 유사도로 구축 → 관련도 점수가 0~1 정상 범위로 나온다.
    # (기본 L2 거리는 OpenAI 임베딩에서 점수가 0.01 수준으로 왜곡됨)
    vs = FAISS.from_documents(
        all_docs, embeddings, distance_strategy=DistanceStrategy.COSINE
    )
    return vs, len(all_docs), failed


# --------------------------------------------------------------------------- #
# 벡터 DB 구축
# --------------------------------------------------------------------------- #
if build:
    if not api_key:
        st.sidebar.error("먼저 OpenAI API Key 를 입력하세요.")
    else:
        # 선택한 파일(경로) + 업로드 파일(메모리 버퍼) 목록 구성
        # '~$' 잠금/임시 파일은 제외
        paths = []
        for name in selected_names:
            if name.startswith("~$"):
                continue
            paths.append((os.path.join(DATA_DIR, name), name))

        for fname, fbytes in st.session_state.uploaded_store.items():
            # 세션에 보관된 업로드 파일 (위젯 초기화와 무관하게 유지됨)
            paths.append((io.BytesIO(fbytes), fname))

        if not paths:
            st.sidebar.error("학습할 엑셀 파일을 하나 이상 선택/업로드하세요.")
        else:
            with st.spinner("CSV 변환 및 벡터 DB 구축 중..."):
                # BytesIO 는 해시 불가하므로 이름 목록만 캐시 시그니처로 사용
                signature = tuple(sorted(n for _, n in paths))
                build_vectorstore.clear()  # 재구축을 위해 캐시 초기화
                vs, n_docs, failed = build_vectorstore(signature, paths, api_key)
                n_files = len(paths) - len(failed)
                # 재구축 후에도 기존에 학습된 Q&A 지식을 유지
                add_learned_to_store(vs)
                st.session_state.vectorstore = vs
                st.session_state.indexed_info = (n_files, n_docs)
                # 디스크에 저장 → 일반 사용자 세션에서도 자동 로드되어 공유됨
                shared_ok = True
                try:
                    save_index(vs, n_files, n_docs)
                except Exception as e:
                    shared_ok = False
                    save_err = f"{type(e).__name__}: {e}"
            if shared_ok:
                st.sidebar.success(
                    f"완료! {n_files}개 파일 · {n_docs}개 문서 인덱싱 (모든 사용자 공유)"
                )
            else:
                st.sidebar.success(
                    f"완료! {n_files}개 파일 · {n_docs}개 문서 인덱싱 "
                    "(이 세션에서만 사용 가능)"
                )
                st.sidebar.warning(f"디스크 저장 실패로 공유되지 않았습니다: {save_err}")
            if failed:
                st.sidebar.warning(
                    "다음 파일은 건너뛰었습니다:\n"
                    + "\n".join(f"- {n}: {m}" for n, m in failed)
                )
            st.rerun()  # 상태 지표(사이드바)를 즉시 갱신


# --------------------------------------------------------------------------- #
# 채팅 프롬프트
# --------------------------------------------------------------------------- #
PROMPT = PromptTemplate(
    template=(
        "당신은 회사의 계정과목 편성기준 자료를 안내하는 "
        "한국어 어시스턴트입니다.\n"
        "아래 '검색된 데이터'를 근거로 최대한 도움이 되게 답변하세요.\n"
        "- 질문에 구체적 품목/상황(예: '공장 선풍기 구매')이 나오면, 그 "
        "물건이나 지출의 '성격'을 추론하세요. 예: 선풍기·집기 → 비품/소모품, "
        "회식 → 복리후생, 명함 인쇄 → 인쇄비. 그런 다음 검색된 데이터에서 "
        "가장 잘 맞는 계정과목/세목을 찾아 안내하세요.\n"
        "- 질문의 단어가 데이터에 그대로 없더라도, 의미가 비슷하거나 상위 "
        "개념(비품, 소모품, 사무용품 등)으로 매칭되는 항목이 있으면 그것을 "
        "근거로 안내하고, 어떤 항목을 참고했는지 밝히세요.\n"
        "- 같은 '항목' 아래 여러 '세목'이 있을 때(예: 회의비→부서회의비/"
        "임원업무추진비, 복리후생비→음식료대/식대보조 등)는, 각 세목의 "
        "'세목개요'를 꼼꼼히 비교해 상황에 가장 정확히 맞는 세목 하나를 "
        "고르세요. 대상(임원/부서/개인), 목적, 부서, 영업/비영업, 금액 기준 "
        "등 세목을 가르는 조건을 근거로 판단하고, 왜 그 세목인지와 비슷하지만 "
        "제외한 세목이 있으면 그 이유도 한 줄로 밝히세요.\n"
        "- 답변에는 반드시 '항목'과 '세목'을 함께 명시하세요 "
        "(예: 소모품비 > 일반사무용품 및 비품).\n"
        "- 세목 판단에 필요한 정보가 부족하면(예: 임원용인지 부서용인지) "
        "후보 세목을 나눠 제시하고, 어떤 정보가 있으면 확정되는지 되물으세요.\n"
        "- 확신이 낮으면 가장 가능성 높은 후보 1~3개를 이유와 함께 제시하세요.\n"
        "- 정말로 관련된 항목이 하나도 없을 때만 '해당 내용은 자료에서 찾지 "
        "못했습니다'라고 답하세요.\n"
        "- 데이터에 없는 계정과목명이나 코드를 지어내지 마세요.\n"
        "- '[학습된 Q&A]' 항목은 과거 관리자가 확인·승인한 답변이니 우선 "
        "참고하세요. 단, 계정과목 편성기준 자료와 충돌하면 자료를 우선합니다.\n"
        "- '이전 대화'가 있으면 맥락을 이어서 답하세요. 후속 질문(예: "
        "'그럼 수선비는 아니야?')은 직전 주제에 대한 것으로 해석하세요.\n\n"
        "{rules}"
        "{history}"
        "검색된 데이터:\n{context}\n\n"
        "질문: {question}\n\n"
        "답변:"
    ),
    input_variables=["rules", "history", "context", "question"],
)


# --------------------------------------------------------------------------- #
# 출처(근거 문서) 렌더링 헬퍼
# --------------------------------------------------------------------------- #
def render_sources(sources, hidden=0, expanded=False):
    if not sources:
        return
    label = f"🔎 근거 문서 {len(sources)}건 보기"
    if hidden > 0:
        label += f"  (관련도 낮은 {hidden}건 숨김)"
    with st.expander(label, expanded=expanded):
        for i, s in enumerate(sources, 1):
            score = f" · 관련도 {s['score']}" if "score" in s else ""
            st.markdown(f"**{i}. 출처: `{s['source']}` (행 {s['row']})**{score}")
            st.code(s["content"], language="text")


# --------------------------------------------------------------------------- #
# LLM 질문 확장 : 자연어 질문을 회계 계정과목 검색용 키워드로 변환
#   예) "공장에 선풍기 하나 샀어" → "비품 소모품 사무용품 구매 집기"
#   물건/행위의 '성격'을 추론해 검색 재현율을 높인다.
# --------------------------------------------------------------------------- #
def expand_query_llm(question: str, llm) -> str:
    try:
        prompt = (
            "다음 질문을 회사 '계정과목 편성기준' 자료에서 검색하기 위한 "
            "핵심 키워드로 바꿔주세요. 구매/지출 대상의 성격(예: 비품, 소모품, "
            "사무용품, 수수료, 교육, 여비 등)을 추론해서 포함하고, 유의어도 "
            "함께 나열하세요. 설명 없이 공백으로 구분된 키워드만 출력하세요.\n\n"
            f"질문: {question}\n키워드:"
        )
        out = llm.invoke(prompt).content.strip()
        # 한 줄, 너무 길지 않게 제한
        return " ".join(out.replace("\n", " ").split())[:200]
    except Exception:
        return ""


def build_history(messages, max_turns=3):
    """직전 대화(최근 max_turns 왕복)를 프롬프트용 문자열로 만든다."""
    recent = messages[-(max_turns * 2):]
    lines = []
    for m in recent:
        who = "사용자" if m["role"] == "user" else "assistant"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


def contextualize(question, history, llm):
    """후속 질문을 대화 맥락으로 채워 '독립적으로 이해되는' 질문으로 바꾼다.

    예) 이전에 '공장 선풍기 구매' 이야기 → '수선비는 아니야?'
        → '공장 선풍기 구매를 수선비로 처리하는 것이 맞나요?'
    """
    if not history.strip():
        return question
    try:
        p = (
            "아래 대화 맥락을 참고해, 마지막 사용자 질문을 그 자체로 이해되는 "
            "완전한 질문으로 바꿔주세요. 대명사·생략된 대상을 이전 맥락으로 "
            "채우되, 새로운 정보를 지어내지 마세요. 질문 문장만 출력하세요.\n\n"
            f"대화:\n{history}\n\n마지막 질문: {question}\n완전한 질문:"
        )
        out = llm.invoke(p).content.strip()
        return out or question
    except Exception:
        return question


# --------------------------------------------------------------------------- #
# 한 개의 질문에 답변 생성 (입력창·예시버튼 공통 진입점)
# --------------------------------------------------------------------------- #
def answer_question(question: str):
    # 직전 대화 맥락 (현재 질문을 추가하기 전에 확보)
    history = build_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("답변 생성 중..."):
            llm = ChatOpenAI(model=MODEL_NAME, temperature=0, api_key=api_key)

            # 0) 후속 질문을 독립형으로 재구성 → 검색 정확도 향상
            standalone = contextualize(question, history, llm)

            # 검색어 확장 = 독립형 질문 + 업무규칙 용어 + LLM 추론 키워드
            matched = match_rules(standalone, load_rules())
            expand_terms = []
            for r in matched:
                expand_terms.extend(r.get("answer_terms", []))
            llm_terms = expand_query_llm(standalone, llm)  # 성격 추론 키워드
            search_query = " ".join(
                [standalone] + expand_terms + ([llm_terms] if llm_terms else [])
            )
            rules_text = ""
            if matched:
                rules_text = (
                    "먼저 적용할 회사 업무 규칙 (검색 데이터보다 우선):\n"
                    + "\n".join(f"- {r['rule']}" for r in matched)
                    + "\n\n"
                )

            # 1) 관련도 점수와 함께 넉넉히 검색 (LLM 컨텍스트는 넓게)
            #    동일 항목의 여러 세목을 함께 확보하기 위해 넉넉히 가져온다.
            context_k = max(top_k, 16)
            scored = st.session_state.vectorstore.similarity_search_with_relevance_scores(
                search_query, k=context_k
            )
            context = "\n\n".join(
                f"[출처: {d.metadata.get('source', '?')} / 행 "
                f"{d.metadata.get('row', '?')}]\n{d.page_content}"
                for d, _ in scored
            )

            # 2) 화면 표시 출처
            #    FAISS 관련도 점수는 지표에 따라 절대 스케일이 달라(음수 등)
            #    절대 임계값이 부정확하다. 검색 결과 내에서 0~1 로 정규화해
            #    상대 관련도를 보여주고, 순위대로 상위 top_k 를 표시한다.
            raw = [s for _, s in scored]
            lo, hi = (min(raw), max(raw)) if raw else (0.0, 0.0)

            def _norm(s):
                return (s - lo) / (hi - lo) if hi > lo else 1.0

            norm_scored = [(d, _norm(s)) for d, s in scored]  # best-first 유지
            filtered = [(d, ns) for d, ns in norm_scored if ns >= min_score][:top_k]
            if not filtered and norm_scored:
                filtered = norm_scored[:top_k]  # 최소한 상위 몇 건은 표시

            history_text = f"이전 대화:\n{history}\n\n" if history.strip() else ""
            chain = PROMPT | llm
            answer = chain.invoke(
                {
                    "rules": rules_text,
                    "history": history_text,
                    "context": context,
                    "question": question,
                }
            ).content

        st.markdown(answer)

        sources = [
            {
                "source": d.metadata.get("source", "?"),
                "row": d.metadata.get("row", "?"),
                "content": d.page_content,
                "score": round(float(ns), 2),
            }
            for d, ns in filtered
        ]
        hidden = max(0, len(norm_scored) - len(sources))
        render_sources(sources, hidden, expanded=False)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )

    # 질의응답을 검수 대기 목록에 기록 (관리자가 나중에 학습 여부 결정)
    log_pending_qa(question, answer, "관리자" if IS_ADMIN else "사용자")
    # 질문 빈도 집계 (예시 질문 자동 노출용)
    bump_query_stat(question)


# --------------------------------------------------------------------------- #
# 빈 화면(환영) : 익숙한 챗봇처럼 예시 질문 카드 제공
# --------------------------------------------------------------------------- #
EXAMPLE_QUESTIONS = [
    "택배 보낸 건 어떻게 처리해?",
    "임직원 건강검진비는 어떤 계정과목이야?",
    "교육훈련비 세목에는 뭐가 있어?",
    "환경관리비는 어떤 계정과목이야?",
]


def render_welcome():
    st.markdown("#### 👋 무엇을 도와드릴까요?")
    tops = get_top_questions(EXAMPLE_QUESTIONS, n=4)  # [(질문, 빈도), ...]
    has_frequent = any(c > 1 for _, c in tops)
    if has_frequent:
        st.caption("🔥 자주 묻는 질문이에요. 눌러서 시작하거나 하단에 직접 질문하세요.")
    else:
        st.caption("아래 예시를 눌러 시작하거나, 하단 입력창에 직접 질문하세요.")
    cols = st.columns(2)
    for i, (q, c) in enumerate(tops):
        label = f"{q}   ·  🔥 {c}회" if c > 1 else q
        if cols[i % 2].button(label, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending_question = q
            st.rerun()


# --------------------------------------------------------------------------- #
# 메인 : (준비 상태 확인) → 대화 렌더링 → 입력 처리
# --------------------------------------------------------------------------- #
service_ready = api_key and st.session_state.vectorstore is not None

# 일반 사용자인데 아직 준비가 안 됐으면 안내만 표시하고 종료
if not service_ready and not IS_ADMIN:
    if not api_key:
        st.info("🛠️ 서비스 준비 중입니다. (관리자 설정 필요) 잠시 후 다시 시도해 주세요.")
    else:
        st.info("🛠️ 데이터 준비 중입니다. 관리자가 자료를 등록하면 이용할 수 있습니다.")
    st.stop()

# 1) 기존 대화 렌더링
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))

# 2) 입력 수집 (직접 입력 + 예시버튼 pending)
typed = st.chat_input("무엇이든 물어보세요. (예: 택배 보낸 건 어떻게 처리해?)")
question = typed or st.session_state.pending_question
st.session_state.pending_question = None

# 3) 아직 대화가 없고 들어온 질문도 없으면 환영 화면
if not st.session_state.messages and not question:
    render_welcome()

# 4) 질문 처리 (가드 — 주로 관리자용 안내)
if question:
    if not api_key:
        st.warning(
            "OpenAI API Key 가 설정되지 않았습니다. "
            "(관리자: 사이드바에 키 입력 또는 서버 환경변수 OPENAI_API_KEY 설정)"
        )
        st.stop()
    if st.session_state.vectorstore is None:
        st.warning("아직 학습된 데이터가 없습니다. (관리자: 벡터 DB 를 먼저 구축하세요)")
        st.stop()
    answer_question(question)
