# Chương 5: Ký ức của Agent (`feya_assistant` + `ReMe`, `OpenJudge` & `TuFT`)

Thư mục này mở đầu **Phần 2** với trợ lý cá nhân **Feya** chạy trực tiếp trên **`agentscope==2.0.13`**, kết hợp **`ReMe`** (`reme-ai==0.4.2.3`), **`OpenJudge`** (`py-openjudge==0.2.5`), **`LocalEmbeddingModel`** (`fastembed`, 384 chiều ONNX, offline) và cấu hình máy chủ **`TuFT`** chuẩn upstream.

## Phiên bản đã xác minh

Cài chung trong **1 lockfile duy nhất** (không xung đột dependency, giữ cố định `agentscope==2.0.13`):

- `agentscope==2.0.13`
- `reme-ai==0.4.2.3`
- `py-openjudge==0.2.5`

## Cấu trúc thư mục

| File / Thư mục | Vai trò |
| --- | --- |
| `data/feya_history.json` | 8 phiên hội thoại tiếng Việt kiểu LoCoMo (`sess-00`–`sess-07`, thay đổi địa chỉ kèm bản bổ sung trễ `19/06`, kế hoạch đọc sách tách `scope` khỏi chạy bộ, quan hệ 2-hop dự án *Sao Khuê*, chi tiết bị cắt trong tóm tắt quán *Mây Chiều*, câu hỏi không căn cứ & 5 `eval_cases`; mọi `quote` khớp nguyên văn `source_turn_id`). |
| `feya_assistant/memory_strategies.py` | `TemporalMemoryStore` (bitemporal SQLite + `commit_if_unchanged`), `RelationGraphMemory` (A-MEM nhẹ + BFS multi-hop + `expand_evidence` có ngân sách), `UserProfileMemory`, `SummaryReadbackIndex`. |
| `feya_assistant/reme_bridge.py` | `create_reme_middleware` (nhúng `ReMeMiddleware` in-process kèm `LocalEmbeddingModel`, tái sử dụng được ở Chương 7), `write_reme_daily_card`, `reindex_reme_workspace`, `search_reme_memories`, `start_reme_http_embedding_adapter`. |
| `feya_assistant/evaluator.py` | `compute_token_f1` (offline, không kéo `jieba`), `compute_evidence_recall`, `evaluate_memory_recall` (`CorrectnessGrader`), `evaluate_memory_write` (`MemoryAccuracyGrader` + `MemoryDetailPreservationGrader`). |
| `feya_assistant/main.py` | `MemoryCandidate`, `validate_candidates_against_source`, `extract_memory_candidates` (DeepSeek structured output — baseline Lab 5-5), `build_feya_memory_tools`, `build_feya_agent` và CLI. |
| `configs/tuft_memory_writer.yaml` | Cấu hình máy chủ `TuFT` chuẩn `agentscope-ai/TuFT` cho fine-tuning LoRA SFT memory writer (`capabilities: [training]`, `Qwen/Qwen3-4B`). |
| `tests/test_ch05_offline.py` | 16 kiểm thử offline (0 LLM token): bitemporal (`valid_to`, ISO `YYYY-MM-DD`, append-only `commit_if_unchanged` cập nhật `received_on`), multi-hop A-MEM (lexical word-overlap + không lặp `dropped_ids`), summary readback, fixture/profile (chống `pending` ghi đè `fact`/`plan`), `ReMeMiddleware` + local embedding offline, offline evaluator, schema YAML `TuFT`, kiểm chứng `quote`/ngày phiên, idempotent `populate_stores_from_history`, system prompt khớp `enable_reme`, và surfacing lỗi `Evaluation error:` cho cả `evaluate_memory_write` lẫn `evaluate_memory_recall`. |
| `tests/test_ch05_live.py` | 3 kịch bản live DeepSeek + OpenJudge: Naive vs Bitemporal/ReMe, Multi-hop + Summary Readback, OpenJudge chấm 4 câu hồi tưởng + Memory Writer graders. |

## Cách chạy

Từ thư mục gốc repo (các lệnh live cần `DEEPSEEK_API_KEY` trong `.env`):

```bash
# 1. Cài thêm extras của Chương 5
uv sync --python 3.12 --extra dev --extra rag --extra memory

# 2. Kiểm thử offline (0 LLM token)
uv run pytest code/chapter05/tests/test_ch05_offline.py -v

# 3. Kiểm thử đầy đủ (16 offline + 3 live DeepSeek & OpenJudge, 0 warnings)
uv run pytest code/chapter05/tests/ -v -s

# 4. Chạy CLI Feya demo & structured memory writer
uv run python -m chapter05.feya_assistant.main --mode demo
uv run python -m chapter05.feya_assistant.main --mode extract \
  --message "Mình đang cân nhắc đổi sang đọc buổi sáng, chưa quyết định đâu, buổi tối vẫn giữ nguyên."
```

## Lưu ý kỹ thuật & an toàn

- **`ReMeMiddleware` in-process:** Không cần khởi chạy HTTP embedding server vì `LocalEmbeddingModel` được tiêm thẳng vào component `as_embedding/default` trong `ReMeMiddleware._ensure_started()`. Nếu dùng `reme` standalone qua HTTP yêu cầu OpenAI `/v1/embeddings`, gọi `start_reme_http_embedding_adapter()`.
- **Runtime dirs:** Mọi dữ liệu tạm (`feya_temporal.db`, `reme_workspace/`) mặc định nằm trong **`code/chapter05/outputs/`** (đã gitignore), không ghi vào `code/chapter05/data/`.
- **Phân quyền headless:** Khi bật `allow_write_tool=True`, `build_feya_agent()` cấp `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})` riêng cho `record_temporal_event` (đã ghim `default_entity` trong closure) để chạy không treo `ASK`.
- **Tài liệu đầy đủ:** Xem [`../../docs/part02/introduction.md`](../../docs/part02/introduction.md) và [`../../docs/part02/chapter05.md`](../../docs/part02/chapter05.md).
