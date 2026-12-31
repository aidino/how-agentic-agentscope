# Final Project — AI-Agent Consultant (`code/final_project/`)

Ứng dụng thực chiến tổng hợp toàn bộ 10 chương `how-agentic-agentscope` trên **`agentscope==2.0.13`**: tra cứu lai Hybrid RAG (`ZvecStore 384d ∪ BM25 + RRF`), bảng chữ ký API thật `ApiSymbolIndex` (Standalone 1A), ký ức 0-LLM `ReMe`, sổ cái SQLite WAL đơn điệu, pipeline `SOPEngine` 4 bước, kiểm chứng 2 lớp trong sandbox `bwrap --unshare-all`, CLI 6 lệnh và FastAPI Service (`agentscope.app.create_app`).

Xem thêm:
- Tài liệu kiến trúc & trace thật: [`docs/final_project/architecture.md`](../../docs/final_project/architecture.md)
- Hướng dẫn `vLLM` / `llama-server` GGUF trên RTX 3070 8 GB: [`docs/final_project/vllm-gemma4-guide.md`](../../docs/final_project/vllm-gemma4-guide.md)

---

## 1. Cài đặt & khởi chạy Local LLM (tùy chọn khi dùng `--backend vllm`)

```bash
# Cài môi trường .venv-vllm tách biệt (không chạm .venv gốc agentscope==2.0.13)
bash code/final_project/scripts/install_vllm.sh

# Khuyến nghị trên RTX 3070 8 GB (Quyết định 2B): llama-server Gemma 4 E4B Q4_0 (4.80 GiB, ~100 tok/s, -c 12288)
bash code/final_project/scripts/serve_llama_gguf.sh e4b

# Dành cho GPU >= 12-16 GB VRAM: vLLM (w4a16-ct)
bash code/final_project/scripts/serve_vllm.sh e4b
```

Kiểm tra server local (`GET /v1/models`, plain VN, reasoning `"9"`, tool call `get_server_metrics`, VRAM):

```bash
uv run python code/final_project/scripts/probe_vllm.py \
  --base-url http://127.0.0.1:8000/v1 \
  --timeout 180
```

> Nếu muốn chạy ngay trên DeepSeek Cloud (không cần bật server local), chỉ cần thêm `--backend deepseek` (với `DEEPSEEK_API_KEY` trong `.env`).

---

## 2. CLI — 6 lệnh (`final_project.consultant.cli`)

Các cờ backend dùng chung cho `probe`, `consult`, `blueprint`, `console`, `serve`:
`--backend vllm|local|deepseek`, `--profile e4b|e2b`, `--model <name>`, `--base-url <url>`, `--context-size <int>`, `--max-tokens <int>`, `--temperature <float>`, `--index-dir <path>`, `--db-path <path>`, `--work-dir <path>`, `--user-id <id>`.

```bash
# 1. Xây / làm mới chỉ mục Hybrid RAG (ZvecStore + BM25) và ApiSymbolIndex
uv run python -m final_project.consultant.cli index [--force] [--index-dir <dir>] [--json]

# 2. Kiểm tra endpoint backend và tool calling
uv run python -m final_project.consultant.cli probe --backend deepseek [--timeout 15.0] [--skip-tool-check] [--json]

# 3. Tư vấn nhanh chỉ đọc kèm trích dẫn docs/ và code/
uv run python -m final_project.consultant.cli consult \
  "Nên dùng chương nào và API nào của AgentScope 2.0.13 để theo dõi server an toàn?" \
  --backend vllm [--remember] [--auto-memory] [--json]

# 4. Chạy SOPEngine 4 bước xuất BLUEPRINT.md + code Standalone đã kiểm chứng
uv run python -m final_project.consultant.cli blueprint \
  "Tôi muốn làm một AI Agent kết nối và theo dõi server của tôi bằng kiến thức khóa học này" \
  --backend deepseek [--out-dir <dir>] [--max-repair-rounds 2] [--judge] [--no-bwrap] [--json]

# 5. Mở hội thoại tương tác trên terminal (launch_console + fallback readline)
uv run python -m final_project.consultant.cli console --backend vllm [--auto-memory]

# 6. Chạy FastAPI Consultant Service qua uvicorn (mặc định cổng 8080 để tránh trùng 8000)
uv run python -m final_project.consultant.cli serve \
  --backend vllm --host 127.0.0.1 --port 8080 [--no-bwrap] [--no-local-embedding-reme]
```

*(Mã thoát của `blueprint`: `0` nếu `VERIFIED`, `1` nếu `UNVERIFIED`.)*

---

## 3. FastAPI Service & ví dụ `curl`

Mọi route `/api/v1/*` nhận header `X-User-ID` tùy chọn (mặc định `"default"`). Riêng `GET /healthz` không yêu cầu header.

```bash
# Kiểm tra sức khỏe service, chỉ mục và bwrap
curl -s http://127.0.0.1:8080/healthz | uv run python -m json.tool

# Tư vấn nhanh (đồng bộ)
curl -s -X POST http://127.0.0.1:8080/api/v1/consult \
  -H "Content-Type: application/json" \
  -H "X-User-ID: engineer-01" \
  -d '{"question": "Cách dùng BubblewrapBackend cô lập mạng?", "remember": true}' \
  | uv run python -m json.tool

# Deep Blueprint bất đồng bộ (mặc định trả HTTP 202 Accepted + session_id)
curl -i -X POST http://127.0.0.1:8080/api/v1/blueprint \
  -H "Content-Type: application/json" \
  -H "X-User-ID: engineer-01" \
  -d '{"request": "Xây AI Agent theo dõi server bằng kiến thức khóa học", "max_repair_rounds": 2}'

# Theo dõi tiến độ thời gian thực qua SSE
curl -N -H "X-User-ID: engineer-01" \
  http://127.0.0.1:8080/api/v1/sessions/<session_id>/events

# Hoặc chờ trọn kết quả đồng bộ (?wait=true)
curl -s -X POST "http://127.0.0.1:8080/api/v1/blueprint?wait=true" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: engineer-01" \
  -d '{"request": "Xây AI Agent theo dõi server", "enable_judge": false}' \
  | uv run python -m json.tool

# Liệt kê / xem chi tiết sổ cái SQLite theo user
curl -s -H "X-User-ID: engineer-01" "http://127.0.0.1:8080/api/v1/sessions?limit=20"
curl -s -H "X-User-ID: engineer-01" "http://127.0.0.1:8080/api/v1/sessions/<session_id>"
```

---

## 4. Kiểm thử Offline & Live (`pytest`)

```bash
# Bộ kiểm thử offline đầy đủ (không cần GPU hay API key)
uv run pytest code/final_project/tests/test_final_offline.py -v -W error

# Live với Local Gemma 4 (cần serve_llama_gguf.sh hoặc serve_vllm.sh đang chạy ở cổng 8000)
CONSULTANT_TEST_BACKEND=vllm uv run pytest code/final_project/tests/test_final_live.py -v -s

# Live với DeepSeek Cloud (cần DEEPSEEK_API_KEY trong .env)
CONSULTANT_TEST_BACKEND=deepseek uv run pytest code/final_project/tests/test_final_live.py -v -s

# Tùy chọn ghi đè max_tokens cho chẩn đoán live
CONSULTANT_TEST_BACKEND=deepseek CONSULTANT_LIVE_MAX_TOKENS=8192 \
  uv run pytest code/final_project/tests/test_final_live.py -v -s
```

---

## 5. Lưu ý cấu trúc & git hygiene

- Thư mục `code/` **cố ý không có `__init__.py`** để không che khuất module chuẩn `code` của Python; import qua namespace `final_project.*` và `shared.*`.
- Không commit `.env`, `.venv-vllm/`, weights `.gguf`/`.safetensors` (mặc định lưu ngoài repo tại `~/.cache/huggingface/gemma4-gguf/`), `*.db*` hay `code/final_project/outputs/` (tất cả đã được thêm vào `.gitignore`).
