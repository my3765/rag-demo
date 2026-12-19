"""
PDF -> JSONL 변환 -> 라인 단위 chunking -> ChromaDB 생성
(기존 JSONL 폴더 입력 방식도 --folder 로 그대로 지원)

사용 예시:
  python chromaDB_build.py --pdf "data/27 학사학위전공심화_웹 261125 (최종).pdf"
  python chromaDB_build.py --folder "./jsonl"
"""
import argparse
import json
import sys
import time
from pathlib import Path

# =========================
# 설정
# =========================
DEFAULT_DB = "./mychroma"
DEFAULT_JSONL_DIR = "./jsonl"
COLLECTION_NAME = "HYWU-RuleDocuments"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")


# =========================
# 0) PDF -> JSONL 변환 (페이지/조각 단위)
# =========================
def pdf_to_jsonl(pdf_path: Path, out_dir: Path, chunk_size: int = 600, overlap: int = 100) -> Path:
    from pypdf import PdfReader

    if not pdf_path.is_file():
        sys.exit(f"[오류] PDF 파일이 없습니다: {pdf_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{pdf_path.stem}.jsonl"

    reader = PdfReader(str(pdf_path))
    rows = []
    step = max(1, chunk_size - overlap)

    for page_no, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if not text:
            continue
        start = 0
        part_no = 0
        while start < len(text):
            chunk = text[start:start + chunk_size].strip()
            if chunk:
                part_no += 1
                rows.append({
                    "id": f"p{page_no}_c{part_no}",
                    "source_doc": pdf_path.name,
                    "page": page_no,
                    "chunk_no": part_no,
                    "text": chunk,
                })
            start += step

    with out_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[PDF->JSONL] {len(reader.pages)}쪽 -> {len(rows)}줄 저장: {out_file}")
    return out_file


# =========================
# 1) 임베딩
# =========================
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def count_truncated(self, texts: list[str]) -> int:
        ids = self.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        return sum(1 for x in ids if len(x) > self.max_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self.torch
        with torch.no_grad():
            tok = self.tokenizer(
                texts, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length
            )
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return vec.tolist()


# =========================
# 2) JSONL 읽기 -> 라인 단위 chunk
# =========================
def read_lines(path: Path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def to_metadata(record: dict, skip_key: str | None) -> dict:
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:
            meta[k] = json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key: str | None) -> tuple[str, str | None]:
    if isinstance(record, dict):
        keys = (text_key,) if text_key else TEXT_KEYS
        for k in keys:
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def load_chunks(folder: Path, recursive: bool, text_key: str | None):
    pattern = "**/*.jsonl" if recursive else "*.jsonl"
    files = sorted(folder.glob(pattern))
    chunks, bad_lines, empty_lines = [], 0, 0
    used_keys = set()

    for fp in files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")
        n_before = len(chunks)
        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty_lines += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"  [경고] JSON 오류 건너뜀: {rel}:{lineno}")
                continue

            text, used = extract_text(record, text_key)
            if not text:
                empty_lines += 1
                continue
            used_keys.add(used)

            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta["source_file"] = rel
            meta["line_no"] = lineno

            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        print(f"  {rel}: {len(chunks) - n_before:,} chunks")

    return files, chunks, bad_lines, empty_lines, used_keys


# =========================
# 3) ChromaDB 생성
# =========================
def build(folder: str, db_path: str, collection_name: str, text_key: str | None,
          recursive: bool, append: bool, embedder=None):
    import chromadb

    folder_p = Path(folder).expanduser()
    if not folder_p.is_dir():
        sys.exit(f"[오류] 폴더가 없습니다: {folder_p}")

    print(f"[1/3] JSONL 읽는 중: {folder_p}")
    files, chunks, bad, empty, used_keys = load_chunks(folder_p, recursive, text_key)
    if not files:
        sys.exit("[오류] .jsonl 파일이 없습니다.")
    if not chunks:
        sys.exit("[오류] 읽은 chunk 가 없습니다.")
    print(f"  -> 파일 {len(files)}개, chunk {len(chunks):,}개 (JSON 오류 {bad}줄, 빈 줄/빈 본문 {empty}줄)")
    print(f"  -> 본문으로 사용한 키: {sorted(k or '(JSON 전체)' for k in used_keys)}")

    print("[2/3] 임베딩 모델 로딩...")
    embedder = embedder or Embedder()
    n_trunc = embedder.count_truncated([c[1] for c in chunks])
    if n_trunc:
        print(f"  [주의] {n_trunc:,}개 chunk 가 {MAX_LENGTH} 토큰을 넘어 뒤쪽이 잘려 임베딩됩니다.")

    print(f"[3/3] ChromaDB 저장: {db_path}")
    Path(db_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)

    if not append:
        try:
            client.delete_collection(collection_name)
            print(f"  기존 컬렉션 '{collection_name}' 삭제 후 새로 생성")
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    t0 = time.time()
    total = len(chunks)
    for i in range(0, total, EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        ids = [b[0] for b in batch]
        docs = [b[1] for b in batch]
        metas = [b[2] for b in batch]
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embedder.embed(docs))
        done = min(i + EMBED_BATCH, total)
        if (done // EMBED_BATCH) % 10 == 0 or done == total:
            print(f"  {done:,}/{total:,} ({done / total:.0%})  경과 {time.time() - t0:.0f}s")

    print(f"\n완료: 컬렉션 '{collection_name}' = {collection.count():,}개 문서  ->  {db_path}")
    return collection


def main():
    ap = argparse.ArgumentParser(description="PDF/JSONL -> ChromaDB 생성")
    ap.add_argument("--pdf", default=None, help="먼저 JSONL로 변환할 원본 PDF 경로")
    ap.add_argument("--folder", default=DEFAULT_JSONL_DIR, help=f"JSONL 폴더 (기본: {DEFAULT_JSONL_DIR})")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"ChromaDB 경로 (기본: {DEFAULT_DB})")
    ap.add_argument("--collection", default=COLLECTION_NAME, help=f"컬렉션 이름 (기본: {COLLECTION_NAME})")
    ap.add_argument("--text-key", default="text", help="본문으로 사용할 JSON 키")
    ap.add_argument("--no-recursive", action="store_true", help="하위 폴더는 읽지 않음")
    ap.add_argument("--append", action="store_true", help="기존 컬렉션을 지우지 않고 upsert")
    a = ap.parse_args()

    if a.pdf:
        pdf_to_jsonl(Path(a.pdf), Path(a.folder))

    build(a.folder, a.db, a.collection, a.text_key, not a.no_recursive, a.append)


if __name__ == "__main__":
    main()