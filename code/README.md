# Mã nguồn `how-agentic-agentscope`

Thư mục `code/` chứa tiện ích dùng chung tối giản (`shared/`), 10 thư mục chương (`chapter01/` … `chapter10/`) và dự án cuối khóa (`final_project/`).

> **Quy ước quan trọng:** Thư mục `code/` **cố ý không có file `__init__.py`** để không che khuất module `code` của thư viện chuẩn Python. Cấu hình `setuptools` (`where = ["code"]`) và `pytest` (`pythonpath = ["code"]`) cho phép import trực tiếp:
>
> ```python
> from shared.config import create_deepseek_model, load_deepseek_credential
> from shared.embeddings import LocalEmbeddingModel, start_local_embedding_server
> from shared.trace_view import TraceSummary, collect_agent_trace, format_trace_markdown
> ```

---

## Cấu trúc `code/shared/`

| File | Vai trò | API chính |
| --- | --- | --- |
| `code/shared/config.py` | Đọc `DEEPSEEK_API_KEY` / biến cấu hình từ `.env`/biến môi trường và tạo `DeepSeekChatModel` | `read_env_value`, `has_deepseek_api_key`, `load_deepseek_credential`, `create_deepseek_model` |
| `code/shared/embeddings.py` | Backend embedding cục bộ (`fastembed` ONNX) cho tiếng Việt & HTTP adapter chuẩn OpenAI | `LocalEmbeddingModel`, `LocalEmbeddingCredential`, `start_local_embedding_server` |
| `code/shared/trace_view.py` | Thu thập `EventBase`, usage, `cache_input_tokens`, tool calls từ `Agent.reply_stream` | `TraceSummary`, `collect_agent_trace`, `format_trace_markdown` |
| `code/shared/tests/test_shared.py` | Unit test offline + kiểm tra kết nối DeepSeek thật | `uv run pytest code/shared/tests/test_shared.py -v` |

`code/shared/` **tuyệt đối không bọc lại** `Agent`, `Toolkit`, `Middleware`, `TeamPipeline` hay `Workspace` — người học luôn thấy API thật của `agentscope==2.0.13` trong từng bài lab.

---

## Bảng lệnh chạy & kiểm thử

| Phạm vi | Extra cần cài | Lệnh chạy test | Trạng thái |
| --- | --- | --- | --- |
| Foundation (`shared/`) | `--extra dev --extra rag` | `uv run pytest code/shared/tests/test_shared.py -v` | ✅ |
| Ch 1 — Nhận thức về Agent | `--extra dev` | `uv run pytest code/chapter01/tests/test_ch01_offline.py -v` | ✅ |
| Ch 2 — Công cụ & Thực thi | `--extra dev` | `uv run pytest code/chapter02/tests/test_ch02_offline.py -v` | ✅ |
| Ch 3 — Hiểu ngữ cảnh | `--extra dev` | `uv run pytest code/chapter03/tests/test_ch03_offline.py -v` | ✅ |
| Ch 4 — Tri thức & Ký ức | `--extra dev --extra rag` | `uv run pytest code/chapter04/tests/test_ch04_offline.py -v` | ✅ |
| Ch 5 — Ký ức của Agent | `--extra dev --extra rag --extra memory` | `uv run pytest code/chapter05/tests/test_ch05_offline.py -v` | ✅ |
| Ch 6 — Cộng tác Đa Agent | `--extra dev --extra memory` | `uv run pytest code/chapter06/tests/test_ch06_offline.py -v` | ✅ |
| Ch 7 — Agent Tự tiến hóa | `--extra dev --extra rag --extra memory` | `uv run pytest code/chapter07/tests/test_ch07_offline.py -v` | ✅ |
| Ch 8 — Agentic RL | `--extra dev --extra rl` | `uv run pytest code/chapter08/tests/test_ch08_offline.py -v` | ✅ |
| Ch 9 — Embodied Agent | `--extra dev` | `uv run pytest code/chapter09/tests/test_ch09_offline.py -v` | ✅ |
| Ch 10 — Agent Infra | `--extra dev --extra infra` | `uv run pytest code/chapter10/tests/test_ch10_offline.py -v` | ✅ |
| **Final Project — AI-Agent Consultant** | `--extra dev --extra rag --extra memory --extra infra` | `uv run pytest code/final_project/tests/test_final_offline.py -v` | ✅ |

> **Chạy toàn bộ 12 bộ kiểm thử offline (0 LLM token; kết quả mới nhất: `176 passed, 1 deselected in 60.25s`):**
>
> ```bash
> uv run pytest code/shared/tests/ code/chapter*/tests/test_*_offline.py code/final_project/tests/test_final_offline.py -k "not test_live_deepseek_smoke" -v
> ```
>
> Mỗi chương còn có kèm bộ kiểm thử trực tiếp với DeepSeek API tại `code/chapterNN/tests/test_chNN_live.py` (cần `DEEPSEEK_API_KEY` trong `.env`). Với Final Project, xem hướng dẫn live (`CONSULTANT_TEST_BACKEND=vllm|deepseek`), CLI 6 lệnh và FastAPI/`curl` tại [`code/final_project/README.md`](final_project/README.md), [`docs/final_project/architecture.md`](../docs/final_project/architecture.md), và [`docs/final_project/vllm-gemma4-guide.md`](../docs/final_project/vllm-gemma4-guide.md).
