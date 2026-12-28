# Hướng dẫn Thiết lập Môi trường

Tài liệu này hướng dẫn thiết lập môi trường chuẩn để chạy toàn bộ 10 chương của giáo trình `how-agentic-agentscope` trên máy cá nhân (Linux, Python 3.12, không cần Docker).

---

## 1. Yêu cầu hệ thống

- **Python:** 3.12 (`requires-python = ">=3.12,<3.13"`, ghim tại `.python-version`)
- **Trình quản lý gói:** [`uv`](https://docs.astral.sh/uv/) (đã kiểm chứng trên `uv 0.13.0`)
- **Khóa API:** `DEEPSEEK_API_KEY` (dùng cho `DeepSeekChatModel` native trong `agentscope==2.0.13`)
- **Sandbox (dùng ở Ch 10):** `/usr/bin/bwrap` (Bubblewrap) — không bắt buộc cài Docker
- **Phần cứng tham chiếu:** CPU + NVIDIA GeForce RTX 3070 (8 GB VRAM); local embedding chạy hoàn toàn bằng ONNX trên CPU

---

## 2. Cài đặt môi trường `uv` & Python 3.12

```bash
# Kiểm tra uv
uv --version

# Cài đặt môi trường nền (core + dev + local embedding/RAG)
uv sync --python 3.12 --extra dev --extra rag
```

Kiểm tra nhanh phiên bản `agentscope` và đảm bảo thư mục `code/` không che khuất module `code` của thư viện chuẩn Python:

```bash
uv run python -c "import agentscope, code; assert agentscope.__version__ == '2.0.13' and hasattr(code, 'InteractiveConsole'); print('OK:', agentscope.__version__, code.__file__)"
```

> **Lưu ý về optional extras:** Không cần cài hết ngay từ đầu. Cài thêm theo từng chương khi cần:
> - Ch 1–3, Ch 9: Core + `--extra dev`
> - Ch 4: thêm `--extra rag` (`agentscope[vdb-zvec,rag]==2.0.13`, `fastembed`)
> - Ch 5, Ch 6, Ch 7: thêm `--extra memory` (`agentscope[memory-reme]==2.0.13`, `py-openjudge`)
> - Ch 8: thêm `--extra rl` (`py-openjudge`, `pyyaml` — không cài PyTorch/vLLM/Ray trên máy 8 GB)
> - Ch 10: thêm `--extra infra` (`agentscope[service,storage-sql]==2.0.13`, `aiosqlite`, `httpx`)

---

## 3. Cấu hình `.env` (DeepSeek API)

Sao chép file mẫu và điền khóa API của bạn:

```bash
cp .env.example .env
```

Nội dung `.env`:

```dotenv
DEEPSEEK_API_KEY=sk-...
```

- File `.env` đã nằm trong `.gitignore` — **tuyệt đối không commit khóa API lên Git**.
- Hàm `shared.config.load_deepseek_credential()` kiểm tra cả biến môi trường `DEEPSEEK_API_KEY` lẫn file `.env` ở thư mục gốc repo, và từ chối giá trị mẫu `your_deepseek_api_key_here`.
- Biến tùy chọn `DEEPSEEK_MODEL` và `LOCAL_EMBEDDING_MODEL` có thể đặt trong `.env` hoặc export ở shell (ưu tiên `os.environ` > `.env` > giá trị mặc định).
- Cả hai model **`deepseek-chat`** và **`deepseek-reasoner`** (có `thinking_block_*` events) đã được kiểm chứng hoạt động với cấu hình `DeepSeekChatModel` của AgentScope 2.0.13.

---

## 4. Tải & sử dụng Local Embedding (không cần API key)

DeepSeek API hiện chỉ hỗ trợ văn bản (không có embedding endpoint). Giáo trình dùng `shared.embeddings.LocalEmbeddingModel(EmbeddingModelBase[str])` chạy cục bộ trên `fastembed` (`onnxruntime`, không kéo PyTorch):

- **Model mặc định:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Số chiều vector:** `384`
- **Dung lượng:** ~0.22 GB (tải từ Hugging Face ở lần chạy đầu tiên; có thể đổi bằng biến `LOCAL_EMBEDDING_MODEL` trong shell hoặc `.env` sang model nằm trong `fastembed.TextEmbedding.list_supported_models()`)
- **Lưu ý tải model (`hf-xet`):** `shared.embeddings` tự đặt `HF_HUB_DISABLE_XET=1` trước khi nạp `fastembed` để tránh lỗi `File exists (os error 17)` từ `hf-xet==1.8.2` trên Linux. Nếu bạn gọi `fastembed` trực tiếp từ script riêng, hãy export `HF_HUB_DISABLE_XET=1`.
- **Cache bền vững (tùy chọn):** Mặc định `fastembed` lưu cache tại `/tmp/fastembed_cache`. Nếu muốn giữ lại qua các lần khởi động lại máy, export `FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed`.

Khi một thành phần Open Stack (ví dụ `reme-ai`) yêu cầu HTTP endpoint chuẩn OpenAI `/v1/embeddings`, bật server cục bộ siêu nhẹ:

```python
from shared.embeddings import start_local_embedding_server

base_url, shutdown = start_local_embedding_server()
try:
    # Gọi POST {base_url}/v1/embeddings hoặc GET {base_url}/health
    ...
finally:
    shutdown()
```

---

## 5. Kiểm tra Bubblewrap (`/usr/bin/bwrap`) cho Ch 10

```bash
which bwrap && bwrap --ro-bind / / /bin/true && echo "bwrap OK"
```

Nếu môi trường Linux chưa bật unprivileged user namespaces, Ch 10 có fallback tự động sang `LocalWorkspace` kèm hướng dẫn cấu hình.

---

## 6. Chạy kiểm thử: Offline vs Live

```bash
# Chỉ chạy test offline (không tốn token DeepSeek)
uv run pytest code/shared/tests/test_shared.py -v -k "not live"

# Chạy toàn bộ (gồm smoke test gọi DeepSeek thật)
uv run pytest code/shared/tests/test_shared.py -v
```

> **Mẹo:** Khi chưa đặt `DEEPSEEK_API_KEY`, bài test `test_live_deepseek_smoke` sẽ tự `skip` thay vì báo lỗi.
