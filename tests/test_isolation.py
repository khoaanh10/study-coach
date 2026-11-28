"""Tách dữ liệu giữa các người học: user A không đọc được tài liệu hay lỗi tư duy của user B."""
from __future__ import annotations

from pathlib import Path

import pytest

import config
from core import db
from core.loader import load_default_samples
from core.rag import DualMemoryKnowledgeBase, LocalNGramEmbeddings


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch) -> Path:
    db_file = tmp_path / "iso.db"
    monkeypatch.setattr(config, "DB_PATH", str(db_file))
    db.init_db(db_file)
    return db_file


SHARED_COVER = "BÁO CÁO NỘI BỘ\nMẫu bìa chung của công ty, dùng cho mọi phòng ban.\n" * 60  # > 2.000 ký tự


def test_doc_id_is_per_learner_and_uses_full_content():
    doc_a = SHARED_COVER + "Doanh thu quý 1 của phòng Alpha là 12 tỷ."
    doc_b = SHARED_COVER + "Kế hoạch tuyển dụng của phòng Beta gồm 5 kỹ sư."
    assert len(SHARED_COVER) > 2000

    # Hai tài liệu chỉ khác phần đuôi (sau 2.000 ký tự đầu) phải có mã khác nhau.
    assert db.make_doc_id("doc", "user_a", doc_a) != db.make_doc_id("doc", "user_a", doc_b)
    # Cùng một nội dung nhưng hai tài khoản khác nhau cũng phải có mã khác nhau.
    assert db.make_doc_id("doc", "user_a", doc_a) != db.make_doc_id("doc", "user_b", doc_a)
    # Ổn định: cùng tài khoản, cùng nội dung thì cùng mã (mở lại tài liệu dùng lại được vector).
    assert db.make_doc_id("doc", "user_a", doc_a) == db.make_doc_id("doc", "user_a", doc_a)
    assert db.make_doc_id("paste", "user_a", doc_a).startswith("paste_")


def test_documents_with_same_cover_do_not_share_chunks(tmp_path: Path):
    """Hai tài liệu cùng trang bìa, khác nội dung: mỗi KB chỉ trả đoạn của chính nó, kể cả khi lưu đĩa chung thư mục."""
    persist = str(tmp_path / "chroma")
    secret_a = "Doanh thu quý 1 của phòng Alpha là 12 tỷ đồng, lợi nhuận gộp 3 tỷ."
    secret_b = "Kế hoạch tuyển dụng của phòng Beta gồm 5 kỹ sư backend trong quý 2."
    sec_a = [{"source": "a.pdf", "page": "[Trang 1]", "topic_hint": "Bìa", "text": SHARED_COVER},
             {"source": "a.pdf", "page": "[Trang 2]", "topic_hint": "Doanh thu", "text": secret_a}]
    sec_b = [{"source": "a.pdf", "page": "[Trang 1]", "topic_hint": "Bìa", "text": SHARED_COVER},
             {"source": "a.pdf", "page": "[Trang 2]", "topic_hint": "Tuyển dụng", "text": secret_b}]
    kb_a = DualMemoryKnowledgeBase(sec_a, embeddings=LocalNGramEmbeddings(), persist_dir=persist)
    kb_b = DualMemoryKnowledgeBase(sec_b, embeddings=LocalNGramEmbeddings(), persist_dir=persist)

    assert kb_a.doc_store._collection.name != kb_b.doc_store._collection.name
    chunks_b, _ = kb_b.retrieve("doanh thu quý 1 phòng Alpha lợi nhuận", top_k=8)
    assert all("Alpha" not in c.content for c in chunks_b)
    chunks_a, _ = kb_a.retrieve("kế hoạch tuyển dụng kỹ sư backend phòng Beta", top_k=8)
    assert all("Beta" not in c.content for c in chunks_a)


def test_shared_kb_mistakes_are_per_learner(temp_db: Path):
    """Một KB dùng chung (như cache của app): lỗi tư duy của A không lọt sang lượt hỏi của B."""
    text, sections, _ = load_default_samples()
    kb = DualMemoryKnowledgeBase(sections, embeddings=LocalNGramEmbeddings(), fallback_text=text)

    db.record_misconception("me", db.DEFAULT_DOC_ID, "Chunking", "Nhầm rằng chunk càng lớn càng chính xác", db_path=temp_db)
    dna_a = db.get_learner_dna("me", db.DEFAULT_DOC_ID, db_path=temp_db)
    dna_b = db.get_learner_dna("senior_demo", db.DEFAULT_DOC_ID, db_path=temp_db)
    secret = "chunk càng lớn càng chính xác"
    assert any(secret in m.description for m in dna_a.active_misconceptions)
    assert not any(secret in m.description for m in dna_b.active_misconceptions)

    query = "chunk lớn có làm truy xuất chính xác hơn không?"
    # A hỏi trước, rồi B hỏi trên cùng KB: B không được thấy lỗi của A.
    seen_a = kb.retrieve_past_mistakes(query, top_k=2, learner_dna=dna_a)
    assert any(secret in m.content for m in seen_a)
    seen_b = kb.retrieve_past_mistakes(query, top_k=2, learner_dna=dna_b)
    assert not any(secret in m.content for m in seen_b)
    # Truy vấn theo từng người không để lại trạng thái trên KB dùng chung.
    assert kb.mistake_store is None
