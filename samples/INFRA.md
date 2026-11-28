# Infra: Study Coach 2.0 — Hạ tầng hoàn chỉnh & Lộ trình 5 tuần đã triển khai

Tài liệu mô tả hạ tầng thực tế của Study Coach 2.0 sau khi hoàn thiện 5 tuần: mọi thành phần dưới đây đã được cài đặt và chạy được, không còn là kế hoạch.

## 1. Tổng quan

```
 Máy dev / máy demo (Windows/Mac/Linux, không cần GPU)
 ┌──────────────────────────────────────────────────────────────────┐
 │ Streamlit UI (app.py · ui_theme.py · ui_theme.css ·              │
 │               illustrations.py)                                  │
 │   st.form (Login/Register/Quiz/Placement) · @st.cache_resource   │
 │   st.context.cookies (phiên đăng nhập qua cookie sc_session)     │
 │      │                                                            │
 │ core/ (Python 3.12)                                              │
 │   contracts · prompts · loader · llm · rag · quiz · adaptive ·   │
 │   coach_graph (LangGraph StateGraph + Context-First Router) ·    │
 │   breakthrough · vision · db · ui_theme                         │
 │      │                     │                       │             │
 │   SQLite                Dual-Memory Chroma       .env / st.secrets│
 │   data/study_coach.db   (doc_store +             (đọc qua          │
 │   11 bảng                scope_store trên đĩa,    config._get_setting)│
 │                         mistake_store tạm)                        │
 └──────┼─────────────────────┼───────────────────────┼─────────────┘
        │                     │                       │
        ▼                     ▼                       ▼
   (file local)         (data/chroma/,          AI Portal (cổng API khóa học)
                         Chroma nhúng)          └► GPT-4o-mini · GPT-4.1-mini
                                                   text-embedding-3-small
 Deploy: Streamlit Community Cloud (từ GitHub subtree SourceCode/)
```

Không có server riêng: ứng dụng chạy trên máy người dùng (hoặc Streamlit Community Cloud), chỉ gọi ra ngoài tới **AI Portal**. Vector store dùng **Chroma** nhúng trong app (`chromadb.PersistentClient`, Dual-Memory), lưu ở `data/chroma/`, không cần server hay dịch vụ vector cloud. Sơ đồ chi tiết: [ARCHITECTURE.html](ARCHITECTURE.html).

## 2. Thành phần cố định

| Thành phần | Chi tiết |
|---|---|
| Ngôn ngữ / môi trường | Python 3.12, `venv` trong `.venv/` (không commit) |
| Giao diện | Streamlit, `streamlit run app.py`, cổng mặc định 8501; thanh điều hướng dọc bằng `st.sidebar`; dùng `st.form`, `@st.cache_resource`, `st.context.cookies` |
| LLM | OpenAI API qua **AI Portal**: `OPENAI_BASE_URL=https://aiportalapi.stu-platform.live/jpe` |
| Model trên cổng | `GPT-4o-mini` (mặc định), `GPT-4.1-mini`, `text-embedding-3-small`. Tên đúng như portal, phân biệt hoa thường |
| Hạn mức | $5/tháng mỗi key. `MAX_INPUT_CHARS = 12000` giới hạn chi phí mỗi lần gọi |
| Lưu trữ | **SQLite** `data/study_coach.db` (11 bảng) + **Chroma** Dual-Memory: `doc_store` và `scope_store` (thêm khi dùng embedding OpenAI) lưu ở `data/chroma/`, đặt tên collection theo loại + model embedding + hash nội dung để mở lại không gọi Embeddings lần nữa; `mistake_store` dựng lại mỗi lần đồng bộ, nằm ở thư mục tạm |
| Mã nguồn | GitLab nội bộ Fsoft Academy `origin/main` (repo đầy đủ) + GitHub `khoaanh10/study-coach` (chỉ chứa `SourceCode/`, để deploy) |
| Kiểm thử | `pytest`, 249 test mock/offline, không cần key |
| Dữ liệu mẫu | `samples/` (trong git) |
| Dữ liệu chạy | `data/` (SQLite, `data/chroma/`, khóa phiên): **không commit**. Trên Streamlit Cloud ổ đĩa không được giữ qua lần khởi động lại/deploy, nên `data/` có thể mất |

## 3. Cấu hình và bí mật

`.env` (đã trong `.gitignore`) cho môi trường local; `st.secrets` cho Streamlit Cloud. Mọi giá trị đọc qua `config._get_setting` (ưu tiên biến môi trường, sau đó `st.secrets`).

| Biến | Ý nghĩa |
|---|---|
| `OPENAI_API_KEY` | Key AI Portal của từng người |
| `OPENAI_BASE_URL` | Địa chỉ cổng API khóa học |
| `OPENAI_MODEL` | Model mặc định (`GPT-4o-mini`) |
| `OPENAI_EMBEDDING_MODEL` | Model embedding, mặc định `text-embedding-3-small` |
| `DB_PATH` | Đường dẫn file SQLite, mặc định `data/study_coach.db` |
| `CHROMA_DIR` | Thư mục lưu vector Chroma, mặc định `data/chroma` |
| `MAX_SESSION_COST_USD` | Ngân sách tối đa mỗi phiên (mặc định 1.0 USD), chặn khi vượt ngưỡng |
| `SESSION_SECRET` | Khóa bí mật ký cookie phiên đăng nhập; để trống thì app tự sinh và lưu ở `data/.session_secret` |

Giao diện **không có ô nhập API key hay Base URL**: hai giá trị này chỉ đọc từ môi trường, vì cấu hình lúc chạy nằm ở biến toàn tiến trình và một người dùng đổi nó sẽ ảnh hưởng mọi phiên khác trên cùng bản deploy.

Quy tắc: mỗi người dùng **key riêng**; không commit credential (`.env`, `.streamlit/secrets.toml`, `*.db`, `.venv/`); không dán key vào chat, issue, ảnh chụp màn hình hay video demo; nghi lộ thì tạo key mới.

## 4. Repo, nhánh, CI/CD

- **GitLab nội bộ (Fsoft Academy):** `origin/main` chứa toàn bộ repo (Documents, TaskList, Slides, SourceCode…).
- **GitHub Deploy repo:** `khoaanh10/study-coach`, nhánh `main`, chỉ chứa thư mục `SourceCode/`, được đồng bộ bằng `git subtree split --prefix=SourceCode`.
- **CD tự động:** mỗi lần đẩy `SourceCode/` lên GitHub Deploy repo, **Streamlit Community Cloud** tự build lại từ `app.py`.
- **CI:** cài `requirements.txt`, `ruff check`, `pytest`; CI **không dùng API key** nên test phải mock LLM.

## 5. Chi phí và giới hạn

- $5/tháng mỗi key; chia nhỏ thành quota theo tuần để không cạn trước hackathon.
- `GPT-4o-mini` mặc định; `GPT-4.1-mini` chỉ khi so sánh hoặc cần chất lượng cao; embedding bằng `text-embedding-3-small`.
- Giữ `MAX_INPUT_CHARS = 12000` để chặn chi phí; cache KB bằng `@st.cache_resource` (`_build_cached_doc_kb`) và giữ vector trong Chroma trên đĩa và cache đồ thị LangGraph đã compile bằng `_GRAPH_CACHE`, giảm rerun và lời gọi embedding lặp lại.
- Telemetry mỗi lời gọi (token vào/ra, độ trễ, chi phí ước tính) ghi vào bảng `llm_calls`; `MAX_SESSION_COST_USD` chặn khi vượt ngân sách phiên.

## 6. Kiểm thử, độ bền và đo chất lượng

- **Test:** `pytest` với 249 test mock/offline, không cần API key, chạy được cả khi tách riêng `SourceCode/`.
- **Eval:** `eval/questions.json` (20 câu) và `eval/holdout.json` (24 câu giữ riêng); kết quả lưu ở `eval/results/` để lập bảng trước/sau. Có thể chạy với embedding OpenAI thật qua `--openai-embeddings`.
- **Độ bền:** retry có backoff khi lỗi tạm thời (quá tải, hết thời gian, mất mạng); chặn khi vượt ngân sách phiên; thông báo tiếng Việt rõ ràng khi PDF scan, văn bản quá ngắn, model trả sai định dạng; từ chối đúng khi câu hỏi ngoài tài liệu; `st.form` giữ thao tác không làm refresh giữa chừng.

## 7. Bảo mật (Bổ sung Auth & Session)

- **Tài khoản:** đăng ký/đăng nhập `username/password`; mật khẩu băm `PBKDF2-SHA256` với 200.000 vòng lặp và salt 16 byte (bảng `users`).
- **Phiên đăng nhập:** Browser Cookie `sc_session` ký **HMAC-SHA256** (32 ký tự hex) bằng khóa `SESSION_SECRET` (`config.get_session_secret`), đọc qua `st.context.cookies`, đặt `SameSite=Lax`, hết hạn sau 7 ngày; **không đưa token lên URL** (query param chỉ được xoá nếu còn sót).
- **Dọn profile cũ:** tự xoá các hồ sơ `user_*` tạo trước đây không có mật khẩu (không nằm trong bảng `users`) khi khởi tạo DB.
- Repo public: không có key, không có dữ liệu cá nhân. Địa chỉ cổng AI Portal xuất hiện trong repo (không phải bí mật nhưng ai cũng thấy).
- File upload xử lý trong bộ nhớ, không lưu lên cloud. Không đưa tài liệu nhạy cảm hay thông tin khách hàng vào demo.
- **File Office:** `.docx` và `.pptx` được đọc bằng thư viện chuẩn, có chặn DTD và giới hạn kích thước giải nén.

## 8. Tiến trình hạ tầng qua 5 tuần (Đã hoàn thiện)

| Tuần | Nội dung đã cài đặt |
|---|---|
| **Tuần 1** | Khung repo, `.venv`, `.env.example`, Streamlit UI, `contracts.py` (Pydantic), `llm.py` (structured output + interface LLM), `quiz.py` (sinh & chấm quiz, `_verify`, `_is_grounded`), `loader.py` (PDF/TXT), AI Portal qua `.env`; SQLite `db.py` khởi tạo |
| **Tuần 2** | Bảng `llm_calls` (telemetry token/độ trễ/chi phí), bảng giá ước tính trong `config.py`, function calling + streaming (`complete_with_tools`, `stream_chat_completion`), retry backoff |
| **Tuần 3** | Embeddings `text-embedding-3-small` + fallback `LocalNGramEmbeddings` chạy CPU, **FAISS** cục bộ, `RecursiveCharacterTextSplitter` chunk có overlap, metadata `[Trang n]`, `extract_concept_map`, chấm Vấn đáp Feynman |
| **Tuần 4** | **FAISS Dual-Memory** (`doc_store` + `mistake_store`) + `scope_store` quyết định trong/ngoài tài liệu độc lập thang điểm embedding; cổng ngoài-tài-liệu; chọn **FAISS Dual-Memory thay cho Pinecone** để chạy không phụ thuộc dịch vụ vector cloud |
| **Tuần 5** | LangGraph `StateGraph` cho Gia sư Socratic (`coach_graph.py`) + Context-First LLM Router `_IntentRouterOutput`; `breakthrough.py` (Cognitive Diff, Production Incident, Trojan Bug-Hunt, Devil's Advocate nạp `INFRA.md`); `vision.py` chấm ảnh bài làm; Auth username/password + cookie `sc_session`; giao diện ứng dụng có thanh điều hướng dọc |
| **Hoàn thiện (cuối tuần 5)** | Bảng `conversations` và `mastery_history`; loader `.docx`/`.pptx`; `core/export.py`; `SESSION_SECRET` cho khóa ký phiên; bỏ nhập key và Base URL trên giao diện; `core/ui_theme.css` chứa toàn bộ CSS; ghim `streamlit>=1.52`; test không còn ghi đè `eval/results/latest_eval.json` |
| **Sau hackathon** | Chuyển vector store từ FAISS trong RAM sang **Chroma** lưu `data/chroma/` (`chromadb`, `langchain-chroma`; eval giữ nguyên 100% bộ chuẩn, 95.8% holdout); giao diện pastel ấm: linh vật mèo SVG, icon minh họa màu cho menu và thẻ số liệu (`core/illustrations.py`), font Nunito, chữ chú thích rút gọn; thêm sơ đồ `Documents/ARCHITECTURE.html` |

## 9. Checklist hạ tầng (Hoàn thành)

- [x] Mỗi người có key riêng và chạy được app trên máy mình
- [x] CI xanh, `main` được bảo vệ, có tag cho từng tuần
- [x] Dữ liệu demo cố định, vector Chroma dựng sẵn trong `data/chroma/`
- [x] Bảng số liệu eval từ tuần 2 đến tuần 5 đã đủ
- [x] Máy trình bày đã cài đủ thư viện, chạy offline với cache
- [x] Còn ngân sách key cho ngày demo
- [x] Không có key nào xuất hiện trong repo, ảnh chụp hay video
- [x] 249 test pytest mock/offline đạt, không cần API key
- [x] Deploy Streamlit Community Cloud tự động từ GitHub `SourceCode/`
