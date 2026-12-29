# Chương 4: Tri thức & Ký ức (`travel_assistant` v4 + `ZvecStore` RAG, Grounding & Cross-Session Memory)

Thư mục này hoàn thiện **Phần 1** bằng **Travel Assistant v4** trực tiếp trên **`agentscope==2.0.13`**: kho tri thức tiếng Việt trên **`ZvecStore`** (`zvec==0.9.0`) + **`LocalEmbeddingModel`** (`fastembed`, 384 chiều), **Hybrid Rerank** (dense cosine + Okapi BM25 không âm + khớp mã thực thể + RRF), kiểm chứng **Grounding & Abstention** qua `RAGMiddleware`, và **ký ức xuyên phiên** bằng cả SQLite revisioned (`PreferenceMemoryStore`) lẫn **`AgenticMemoryMiddleware`** (`MEMORY.md` + `Read`/`Write`).

## Cấu trúc thư mục

| File / Thư mục | Vai trò |
| --- | --- |
| `data/guides/*.md` | 4 cẩm nang du lịch mô phỏng tiếng Việt (`da_lat_guide.md`, `hue_guide.md`, `hoi_an_guide.md`, `transport_rules_2026.md`) có giá vé, giờ mở cửa theo mùa, mã tuyến (`DL-TR-07`, `DL-VT-42`, `HUE-KD-02`, `HA-PC-05`, `LK-BUS-01`) và quy định hoàn đổi. |
| `travel_assistant/rag_setup.py` | `build_travel_knowledge_base` (`TextParser` + `ApproxTokenChunker.Parameters` + `ZvecStore` + `KnowledgeBase` + SHA-256 metadata), `merge_candidate_union`, `hybrid_rerank`, `hybrid_rerank_details`, `hybrid_search_union`, `reciprocal_rank_fusion`, `compute_bm25_scores`, `expand_chunk_neighbors`, `verify_source_version` (chống path traversal). |
| `travel_assistant/main.py` | `PreferenceMemoryStore` (SQLite append-only revisions, `RevisionConflict`, `effective_at`, rút lại `value=None`, thoát ký tự chống breakout `<system-reminder>`), `PreferenceMemoryMiddleware` (`save_travel_preference` validate + `retract_travel_preference`), `JailedMemoryRead`/`JailedMemoryWrite`, `build_search_guides_hybrid_tool`, `build_system_prompt_v4`, `calculate_budget` (chặn số âm), `build_read_source_chunks_tool`, `build_travel_assistant_v4` và CLI (`--no-reset`). |
| `labs/lab4_1_hybrid_retrieval.py` | Lab 4-1 (offline, 0 LLM token): so sánh Dense vs BM25 vs RRF vs Hybrid Rerank (union dense top-K ∪ BM25 top-K) trên 7 truy vấn tiếng Việt (gồm 2 câu paraphrase ngữ nghĩa) với Hit@1, Precision@3, Recall@3, MRR + context expansion (`window=1`). |
| `labs/lab4_2_grounded_answers.py` | Lab 4-2 (`--live`): đối chiếu Không RAG vs `RAGMiddleware` (agentic) có trích dẫn `[source: ...]` và kiểm chứng Abstention ngoài tài liệu. |
| `labs/lab4_3_cross_session_memory.py` | Lab 4-3 (offline SQLite lifecycle + `--live` 2 phiên tách biệt qua `AgenticMemoryMiddleware` với `JailedMemoryRead`/`JailedMemoryWrite` và `max_tokens=1500`). |
| `tests/test_ch04_offline.py` | 15 kiểm thử offline (0 LLM token): path hygiene `outputs/`, roundtrip tiếng Việt `ZvecStore`, UTF-8 chunker, `hybrid_rerank`, RRF (`k=2`), persistence SQLite, revision/backfill/retraction, `RAGMiddleware` static mode + `list_tools()`, quyền `save_travel_preference`, jail `agentic` chặn `.env`/repo root, `search_guides_hybrid` union rescue, validate/retract + escape snapshot, prompt alignment `static`/`agentic`, `calculate_budget` chặn số âm, và `verify_source_version` chống traversal. |
| `tests/test_ch04_live.py` | 3 kịch bản live DeepSeek: Không RAG vs `RAGMiddleware` grounded citation, Abstention trên thông tin thời gian thực vắng mặt, và 2 phiên nhớ sở thích xuyên phiên qua `AgenticMemoryMiddleware`. |

## Cách chạy

Từ thư mục gốc repo (yêu cầu `--extra rag` đã cài trong `.venv`; các lệnh live cần `DEEPSEEK_API_KEY` trong `.env`):

```bash
# 1. Kiểm thử offline (không tốn token LLM)
uv run pytest code/chapter04/tests/test_ch04_offline.py -v

# 2. Chạy toàn bộ 15 offline + 3 live DeepSeek (tổng 18 kiểm thử, 0 warnings)
uv run pytest code/chapter04/tests/ -v -s

# 3. Chạy 3 bài thực hành
uv run python -m chapter04.labs.lab4_1_hybrid_retrieval
uv run python -m chapter04.labs.lab4_2_grounded_answers --live
uv run python -m chapter04.labs.lab4_3_cross_session_memory --live

# 4. Chạy Travel Assistant v4 CLI
uv run python -m chapter04.travel_assistant.main --rag-mode agentic --memory-backend sqlite
uv run python -m chapter04.travel_assistant.main --rag-mode static --memory-backend agentic
```

## Lưu ý bảo mật & phiên bản

- Mọi đường dẫn lưu trữ runtime mặc định (`zvec_db/`, `memory/`, `preferences.db`, `workspace/`) nằm trong **`code/chapter04/outputs/`** (đã nằm trong `.gitignore`), không bao giờ ghi vào `code/chapter04/data/`.
- `ZvecStore` giữ khóa thư mục trên mỗi handle: luôn gọi `await kb.vector_store.__aexit__(None, None, None)` khi kết thúc.
- Mọi công cụ chỉ đọc (`read_source_chunks`, `search_guides_hybrid`, `read_travel_preferences`, `calculate_budget`) được đánh dấu `is_read_only=True`.
- **Cảnh báo bảo mật `.venv` (`PermissionMode.ACCEPT_EDITS` & `Read`):** Trong `agentscope==2.0.13`, `Write._path_in_allowed_working_path` luôn cộng thêm `os.getcwd()` vào danh sách thư mục được phép tự ghi, còn `Read()` có `is_read_only=True` nên đi qua Step 3 fast-path bỏ qua Step 4 `check_permissions()` và đọc được cả `.env`. Vì vậy backend `agentic` **bắt buộc** dùng `JailedMemoryRead`/`JailedMemoryWrite` kiểm tra `Path.resolve().is_relative_to(memory_dir.resolve())` (tắt `is_read_only` tĩnh trên `JailedMemoryRead`, trả `DENY` ở `check_permissions()` và chặn lần nữa trong `call()`). Ở production cũng không nên auto-allow ghi SQLite vào trường nhạy cảm như `dietary_allergy` để tránh memory poisoning.
- Dữ liệu trong `data/guides/*.md` là **dữ liệu mô phỏng học tập** và phải xác nhận lại trước khi khởi hành.
- Xem giáo trình đầy đủ tại [`../../docs/part01/chapter04.md`](../../docs/part01/chapter04.md).
