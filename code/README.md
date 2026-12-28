# Mã nguồn `how-agentic-agentscope`

Thư mục `code/` chứa tiện ích dùng chung tối giản (`shared/`) và 10 thư mục chương (`chapter01/` … `chapter10/`).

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
| `code/shared/config.py` | Đọc `DEEPSEEK_API_KEY` từ `.env`/biến môi trường và tạo `DeepSeekChatModel` | `has_deepseek_api_key`, `load_deepseek_credential`, `create_deepseek_model` |
| `code/shared/embeddings.py` | Backend embedding cục bộ (`fastembed` ONNX) cho tiếng Việt & HTTP adapter chuẩn OpenAI | `LocalEmbeddingModel`, `LocalEmbeddingCredential`, `start_local_embedding_server` |
| `code/shared/trace_view.py` | Thu thập `EventBase`, usage, `cache_input_tokens`, tool calls từ `Agent.reply_stream` | `TraceSummary`, `collect_agent_trace`, `format_trace_markdown` |
| `code/shared/tests/test_shared.py` | Unit test offline + kiểm tra kết nối DeepSeek thật | `uv run pytest code/shared/tests/test_shared.py -v` |

`code/shared/` **tuyệt đối không bọc lại** `Agent`, `Toolkit`, `Middleware`, `TeamPipeline` hay `Workspace` — người học luôn thấy API thật của `agentscope==2.0.13` trong từng bài lab.

---

## Bảng lệnh chạy & kiểm thử

| Phạm vi | Extra cần cài | Lệnh chạy test | Trạng thái |
| --- | --- | --- | --- |
| Foundation (`shared/`) | `--extra dev --extra rag` | `uv run pytest code/shared/tests/test_shared.py -v` | ✅ |
| Ch 1 — Nhận thức về Agent | `--extra dev` | *(sắp cập nhật ở Ch 1)* | ⬜ |
| Ch 2 — Công cụ & Thực thi | `--extra dev` | *(sắp cập nhật ở Ch 2)* | ⬜ |
| Ch 3 — Hiểu ngữ cảnh | `--extra dev` | *(sắp cập nhật ở Ch 3)* | ⬜ |
| Ch 4 — Tri thức & Ký ức | `--extra dev --extra rag` | *(sắp cập nhật ở Ch 4)* | ⬜ |
| Ch 5 — Ký ức của Agent | `--extra dev --extra rag --extra memory` | *(sắp cập nhật ở Ch 5)* | ⬜ |
| Ch 6 — Cộng tác Đa Agent | `--extra dev --extra memory` | *(sắp cập nhật ở Ch 6)* | ⬜ |
| Ch 7 — Agent Tự tiến hóa | `--extra dev --extra rag --extra memory` | *(sắp cập nhật ở Ch 7)* | ⬜ |
| Ch 8 — Agentic RL | `--extra dev --extra rl` | *(sắp cập nhật ở Ch 8)* | ⬜ |
| Ch 9 — Embodied Agent | `--extra dev` | *(sắp cập nhật ở Ch 9)* | ⬜ |
| Ch 10 — Agent Infra | `--extra dev --extra infra` | *(sắp cập nhật ở Ch 10)* | ⬜ |
